from __future__ import annotations

import csv
from pathlib import Path
from .constants import SEVERITY, UNKNOWN
from .ingestion import ClaimRecord
from .claim_understanding import ClaimUnderstanding


def get_issue_family(issue_type: str) -> str:
    """Map issue_type to a general issue family/applies_to text in evidence_requirements.csv."""
    issue_type = issue_type.lower()
    if issue_type in ("dent", "scratch"):
        return "dent or scratch"
    elif issue_type in ("crack", "glass_shatter", "broken_part", "missing_part"):
        return "crack, broken, or missing part"
    elif issue_type in ("crushed_packaging", "torn_packaging"):
        return "crushed, torn, or seal damage"
    elif issue_type in ("water_damage", "stain"):
        return "water, stain, or label damage"
    return "general claim review"


def map_issue_severity(issue_type: str) -> str:
    """Determine severity based on issue_type."""
    issue_type = issue_type.lower()
    if issue_type in ("glass_shatter", "crushed_packaging", "water_damage"):
        return "high"
    elif issue_type in ("broken_part", "missing_part", "crack", "torn_packaging"):
        return "medium"
    elif issue_type in ("scratch", "dent", "stain"):
        return "low"
    elif issue_type == "none":
        return "none"
    return "unknown"


def severity_max(s1: str, s2: str) -> str:
    """Compare two severities and return the higher one."""
    order = {"none": 0, "unknown": 1, "low": 2, "medium": 3, "high": 4}
    val1 = order.get(s1, 1)
    val2 = order.get(s2, 1)
    return s1 if val1 >= val2 else s2


def fuse_evidence_and_risks(
    claim: ClaimRecord,
    understanding: ClaimUnderstanding,
    image_findings: list[dict[str, any]],
    user_history_rows: list[dict[str, str]],
    evidence_req_rows: list[dict[str, str]],
    disable_requirements: bool = False
) -> dict[str, any]:
    """
    Layer 5: Evidence & risk fusion.
    Processes requirements, computes flags, aggregates severity, and validates history.
    """
    claim_object = claim.data.get("claim_object", UNKNOWN)
    
    # Extract claimed items
    claimed_items = getattr(understanding, "claimed_items", [])
    if not claimed_items:
        # Fallback to single fields
        claimed_part = getattr(understanding, "claimed_object_part", UNKNOWN)
        claimed_issue = getattr(understanding, "claimed_issue_type", UNKNOWN)
        claimed_items = [{"part": claimed_part, "issue_type": claimed_issue}]

    # 1. Look up user history
    user_id = claim.user_id
    user_history = {}
    for row in user_history_rows:
        if row.get("user_id") == user_id:
            user_history = row
            break

    # 2. Extract counts & risk flags from user history
    past_claims = int(user_history.get("past_claim_count") or 0)
    accept_claims = int(user_history.get("accept_claim") or 0)
    manual_review_claims = int(user_history.get("manual_review_claim") or 0)
    rejected_claims = int(user_history.get("rejected_claim") or 0)
    last_90_days = int(user_history.get("last_90_days_claim_count") or 0)
    history_flags = user_history.get("history_flags", "").lower()

    # Compute risk score with new balanced formula
    flags_penalty = 0
    if "user_history_risk" in history_flags:
        flags_penalty += 3
    if "manual_review_required" in history_flags:
        flags_penalty += 5
    risk_score = (rejected_claims * 4) + (manual_review_claims * 2) + (last_90_days * 1) + flags_penalty
    user_history_flag_present = (rejected_claims > 0) or (last_90_days > 1) or (history_flags not in ("", "none"))

    # 3. Assess image findings
    matching_object_found = any(f.get("object_match", False) for f in image_findings)
    
    # Check visibility per claimed item
    items_visibility = {}
    for item in claimed_items:
        part = item["part"]
        part_visible = False
        if part == UNKNOWN:
            part_visible = matching_object_found
        else:
            for finding in image_findings:
                if finding.get("depicted_object") != UNKNOWN:
                    if part in finding.get("visible_parts", []):
                        part_visible = True
                        break
        items_visibility[part] = part_visible

    visible_parts_list = [p for p, vis in items_visibility.items() if vis]
    invisible_parts_list = [p for p, vis in items_visibility.items() if not vis]

    # Determine evidence_standard_met
    if len(claim.images) == 0:
        evidence_standard_met = False
        evidence_standard_met_reason = "No images were submitted with the claim."
    elif not any(f.get("depicted_object") != UNKNOWN for f in image_findings):
        evidence_standard_met = False
        evidence_standard_met_reason = "All submitted images failed the pre-check quality or resolution checks."
    elif not matching_object_found:
        evidence_standard_met = False
        evidence_standard_met_reason = f"No images depicting the claimed object type ({claim_object}) were found."
    elif not visible_parts_list:
        evidence_standard_met = False
        p_str = ", ".join([f"'{p}'" for p in items_visibility.keys()])
        evidence_standard_met_reason = f"None of the claimed parts ({p_str}) were visible in any usable image."
    else:
        evidence_standard_met = True
        if invisible_parts_list:
            v_str = ", ".join(visible_parts_list)
            inv_str = ", ".join(invisible_parts_list)
            evidence_standard_met_reason = f"Required visual evidence is present for {v_str}; however, {inv_str} was not visible."
        else:
            evidence_standard_met = True
            evidence_standard_met_reason = "Required visual evidence is present and legible for all claimed parts."

    if disable_requirements:
        evidence_standard_met = True
        evidence_standard_met_reason = "Requirements bypassed (Ablation configuration)."

    # Compute risk flags
    risk_flags = set()

    # Claim/image mismatch
    if len(invisible_parts_list) > 0:
        risk_flags.add("claim_mismatch")

    # Mismatch of object type
    for finding in image_findings:
        if finding.get("depicted_object") != UNKNOWN and not finding.get("object_match", False):
            risk_flags.add("wrong_object")

    # Add wrong_object_part if the VLM explicitly identified wrong_object_part
    for finding in image_findings:
        v_parts = finding.get("visible_parts", [])
        if len(v_parts) > 0:
            any_claimed_part_visible_in_img = any(p in v_parts for p in items_visibility.keys())
            if not any_claimed_part_visible_in_img:
                risk_flags.add("wrong_object_part")

    # Quality & authenticity flags from VLM
    for finding in image_findings:
        for qf in finding.get("image_quality_flags", []):
            risk_flags.add(qf)
        for af in finding.get("authenticity_flags", []):
            if af == "possible_manipulation":
                risk_flags.add("possible_manipulation")
            elif af == "non_original_image":
                risk_flags.add("non_original_image")
            elif af == "text_instruction_present":
                risk_flags.add("text_instruction_present")

    # User history risks
    if user_history_flag_present:
        risk_flags.add("user_history_risk")
    
    # Escalation trigger for high risk score or authenticity flags or incomplete coverage
    manual_review = False
    if risk_score >= 10 or "possible_manipulation" in risk_flags or "text_instruction_present" in risk_flags or len(invisible_parts_list) > 0:
        risk_flags.add("manual_review_required")
        manual_review = True

    # Clean risk flags string representation
    if not risk_flags:
        risk_flags.add("none")
    else:
        risk_flags.discard("none")

    # 4. Aggregate severity
    final_severity = "none"
    for finding in image_findings:
        img_sev = map_issue_severity(finding.get("issue_type", "unknown"))
        final_severity = severity_max(final_severity, img_sev)

    # 5. Supporting Image IDs
    supporting_ids = []
    if evidence_standard_met:
        for index, finding in enumerate(image_findings):
            for part in visible_parts_list:
                if part in finding.get("visible_parts", []) or finding.get("issue_part") == part:
                    supporting_ids.append(claim.images[index].image_id)
                    break
                    
    supporting_ids = sorted(list(set(supporting_ids)))
    if not supporting_ids:
        supporting_ids = ["none"]

    return {
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": evidence_standard_met_reason,
        "risk_flags": ";".join(sorted(list(risk_flags))),
        "severity": final_severity,
        "supporting_image_ids": ";".join(supporting_ids),
        "manual_review_required": manual_review,
        "risk_score": risk_score
    }
