from __future__ import annotations

import json
from .constants import CLAIM_STATUS, UNKNOWN
from .ingestion import ClaimRecord
from .claim_understanding import ClaimUnderstanding
from .llm_provider import call_text_llm


def make_decision(
    claim: ClaimRecord,
    understanding: ClaimUnderstanding,
    image_findings: list[dict[str, any]],
    fusion_results: dict[str, any]
) -> dict[str, any]:
    """
    Layer 6: Decision and Justification.
    Computes claim_status deterministically, then generates natural language justification.
    """
    evidence_standard_met = fusion_results["evidence_standard_met"]
    
    # Extract claimed items
    claimed_items = getattr(understanding, "claimed_items", [])
    if not claimed_items:
        claimed_part = getattr(understanding, "claimed_object_part", UNKNOWN)
        claimed_issue = getattr(understanding, "claimed_issue_type", UNKNOWN)
        claimed_items = [{"part": claimed_part, "issue_type": claimed_issue}]

    # 1. Deterministic Decision Rules per claimed item
    item_statuses = {}
    for item in claimed_items:
        part = item["part"]
        issue = item["issue_type"]
        
        # Check if the part is visible in any usable image
        part_visible = False
        for finding in image_findings:
            if finding.get("depicted_object") != UNKNOWN:
                if part == UNKNOWN or part in finding.get("visible_parts", []):
                    part_visible = True
                    break
        
        if not evidence_standard_met or not part_visible:
            item_statuses[part] = "not_enough_information"
            continue

        # Check image findings for match/contradiction
        matching_findings = []
        contradicting_findings = []
        for finding in image_findings:
            if finding.get("depicted_object") == UNKNOWN:
                continue
            visible_parts = finding.get("visible_parts", [])
            if part != UNKNOWN and part not in visible_parts:
                continue
                
            issue_type = finding.get("issue_type", "unknown")
            issue_part = finding.get("issue_part", "unknown")
            confidence = finding.get("issue_confidence", 0.0)
            
            # Match rules
            issue_matches = (issue_type == issue) or (issue == "broken_part" and issue_type in ("glass_shatter", "crack")) or (issue == "crack" and issue_type == "glass_shatter")
            
            if issue_matches and (issue_part == part or part == UNKNOWN) and confidence >= 0.4:
                matching_findings.append(finding)
            elif (issue_type == "none" or issue_part == "none") and confidence >= 0.5:
                contradicting_findings.append(finding)
            elif issue_type != "none" and not issue_matches and confidence >= 0.6:
                contradicting_findings.append(finding)
                
        if matching_findings:
            item_statuses[part] = "supported"
        elif contradicting_findings:
            item_statuses[part] = "contradicted"
        else:
            item_statuses[part] = "not_enough_information"

    # Aggregate overall status
    has_contradicted = any(s == "contradicted" for s in item_statuses.values())
    has_not_enough = any(s == "not_enough_information" for s in item_statuses.values())
    all_supported = all(s == "supported" for s in item_statuses.values())

    if has_contradicted:
        claim_status = "contradicted"
    elif has_not_enough:
        claim_status = "not_enough_information"
    elif all_supported:
        claim_status = "supported"
    else:
        claim_status = "not_enough_information"

    # Compute valid_image flag
    valid_image = False
    if evidence_standard_met:
        for finding in image_findings:
            if finding.get("depicted_object") != UNKNOWN:
                for part in item_statuses.keys():
                    if part == UNKNOWN or part in finding.get("visible_parts", []):
                        valid_image = True
                        break
            if valid_image:
                break

    # 2. Call cheap LLM to write justifications (claims status justification and evidence standard reason)
    system_instruction = (
        "You are an insurance claim justification writer. You write concise, objective, fact-based justifications "
        "for claim verification decisions based ONLY on the provided structured facts. Do not invent details or deviate."
    )

    prompt = f"""Write an evidence justification and a claim decision justification for this claim:
User Claim: "{claim.data.get('user_claim')}"
Claimed Items: {json.dumps(claimed_items, indent=2)}

Itemized Decision Statuses:
{json.dumps(item_statuses, indent=2)}

Decided Structured Facts:
- evidence_standard_met: {evidence_standard_met} (Reason code: {fusion_results['evidence_standard_met_reason']})
- claim_status: {claim_status}
- supporting_image_ids: {fusion_results['supporting_image_ids']}
- risk_flags: {fusion_results['risk_flags']}
- severity: {fusion_results['severity']}
- valid_image: {valid_image}
- image_findings: {json.dumps(image_findings, indent=2)}

Rules for writing:
1. 'evidence_standard_met_reason': explain in 1 clear sentence why the evidence standard was or was not met, referring to the image IDs and visibility of the claimed parts.
2. 'claim_status_justification': in 1-2 concise sentences, provide the visual proof supporting the claim status.
3. GROUND EVERYTHING: Ground every statement in specific image IDs (e.g. img_1, img_2).
4. MULTI-PART WARNING RULE: If any claimed part had zero visible evidence (status 'not_enough_information' due to not being visible in any usable image), you MUST explicitly state which items were and weren't evaluated.
   REQUIRED PATTERN: "Evidence covers [part X] only ([verdict] via img_N); no image shows [part Y], so that portion of the claim could not be evaluated."
   Replace X with the visible part(s), verdict with its status, img_N with the supporting image ID, and Y with the invisible part(s).
5. Strictly forbid changing any decided fields. Do not write generic fillers like "the image clearly shows damage".

Output exactly in this JSON format:
{{
  "evidence_standard_met_reason": "<reason_text>",
  "claim_status_justification": "<justification_text>"
}}
"""

    gemini_schema = {
        "type": "OBJECT",
        "properties": {
            "evidence_standard_met_reason": {"type": "STRING"},
            "claim_status_justification": {"type": "STRING"}
        },
        "required": ["evidence_standard_met_reason", "claim_status_justification"]
    }

    try:
        response_text = call_text_llm(
            prompt=prompt,
            system_instruction=system_instruction,
            model_tier="cheap",
            response_schema=gemini_schema
        )

        cleaned_text = response_text.strip()
        if cleaned_text.startswith("```json"):
            cleaned_text = cleaned_text[7:]
        if cleaned_text.endswith("```"):
            cleaned_text = cleaned_text[:-3]
        cleaned_text = cleaned_text.strip()

        data = json.loads(cleaned_text)
        evidence_standard_met_reason = data.get("evidence_standard_met_reason", fusion_results["evidence_standard_met_reason"])
        claim_status_justification = data.get("claim_status_justification", "Claim decision is based on visual verification.")

    except Exception:
        # Fallback to simple deterministic justification text
        evidence_standard_met_reason = fusion_results["evidence_standard_met_reason"]
        
        parts_supported = [p for p, s in item_statuses.items() if s == "supported"]
        parts_contradicted = [p for p, s in item_statuses.items() if s == "contradicted"]
        parts_no_ev = [p for p, s in item_statuses.items() if s == "not_enough_information"]
        
        just_parts = []
        if parts_supported:
            just_parts.append(f"Visual evidence in images ({fusion_results['supporting_image_ids']}) supports the claim on {', '.join(parts_supported)}.")
        if parts_contradicted:
            just_parts.append(f"Visual evidence contradicts the claim on {', '.join(parts_contradicted)}.")
        if parts_no_ev:
            just_parts.append(f"No image shows {', '.join(parts_no_ev)}, so that portion of the claim could not be evaluated.")
            
        claim_status_justification = " ".join(just_parts)
        if not claim_status_justification:
            claim_status_justification = "Insufficient image evidence was submitted to verify the claim."

    first_item = claimed_items[0]
    first_part = first_item["part"]
    first_issue = first_item["issue_type"]

    return {
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": evidence_standard_met_reason,
        "risk_flags": fusion_results["risk_flags"],
        "issue_type": first_issue if claim_status == "supported" else ("none" if claim_status == "contradicted" else "unknown"),
        "object_part": first_part,
        "claim_status": claim_status,
        "claim_status_justification": claim_status_justification,
        "supporting_image_ids": fusion_results["supporting_image_ids"],
        "valid_image": valid_image,
        "severity": fusion_results["severity"]
    }
