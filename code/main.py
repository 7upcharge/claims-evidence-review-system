from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from pipeline.ingestion import DatasetError, DatasetPaths, load_dataset, ClaimRecord
from pipeline.claim_understanding import understand_claim
from pipeline.image_analysis import check_image_quality, inspect_image_vlm
from pipeline.fusion import fuse_evidence_and_risks
from pipeline.decision import make_decision
import pipeline.llm_provider as llm_provider


def process_claim_row(
    claim: ClaimRecord,
    user_history_rows: list[dict[str, str]],
    evidence_req_rows: list[dict[str, str]],
    force_no_escalation: bool = False,
    disable_requirements: bool = False
) -> dict[str, Any]:
    """Process a single claim record through the layered pipeline."""
    # Layer 2: Claim understanding
    understanding = understand_claim(claim)
    
    # Layer 3 & 4: Image quality check and VLM inspection
    image_findings = []
    for image_ref in claim.images:
        pre_check = check_image_quality(image_ref.resolved_path)
        finding = inspect_image_vlm(image_ref, claim.data.get("claim_object", "unknown"), pre_check)
        image_findings.append(finding)

    # Escalation routing check
    escalate = False
    if not force_no_escalation:
        # Escalation condition 1: confidence is low on damage (between 0.1 and 0.6)
        low_confidence_damage = any(
            0.0 < f.get("issue_confidence", 0.0) < 0.6 and f.get("issue_type", "none") != "none"
            for f in image_findings
        )
        
        # Escalation condition 2: Part conflicts (claimed part visible but VLM is uncertain or contradicts)
        claimed_part = understanding.claimed_object_part
        claimed_issue = understanding.claimed_issue_type
        conflict_detected = False
        if claimed_part != "unknown":
            visible_count = 0
            for f in image_findings:
                if claimed_part in f.get("visible_parts", []):
                    visible_count += 1
                    # Claimed issue is damage, but image issue is none/unknown with moderate confidence
                    if claimed_issue != "unknown" and claimed_issue != "none":
                        if f.get("issue_type") in ("none", "unknown") and 0.4 <= f.get("issue_confidence", 0.0) < 0.7:
                            conflict_detected = True

        # Escalation condition 3: Multiple images disagree on the same part's damage
        disagreement = False
        if len(image_findings) > 1 and claimed_part != "unknown":
            statuses = []
            for f in image_findings:
                if claimed_part in f.get("visible_parts", []):
                    statuses.append(f.get("issue_type"))
            if len(set(statuses)) > 1:
                disagreement = True

        if low_confidence_damage or conflict_detected or disagreement:
            escalate = True

    # Run escalation if triggered
    if escalate:
        # Re-run visual inspection with the strong model (Gemini 1.5 Pro)
        image_findings = []
        for image_ref in claim.images:
            pre_check = check_image_quality(image_ref.resolved_path)
            finding = inspect_image_vlm(
                image_ref, 
                claim.data.get("claim_object", "unknown"), 
                pre_check, 
                model_tier="strong"
            )
            image_findings.append(finding)

    # Layer 5: Evidence & risk fusion
    fusion = fuse_evidence_and_risks(
        claim, 
        understanding, 
        image_findings, 
        user_history_rows, 
        evidence_req_rows,
        disable_requirements=disable_requirements
    )

    if escalate or fusion["manual_review_required"]:
        # Ensure manual_review_required flag is set in risk_flags
        r_flags = set(fusion["risk_flags"].split(";"))
        r_flags.discard("none")
        r_flags.add("manual_review_required")
        fusion["risk_flags"] = ";".join(sorted(list(r_flags)))

    # Layer 6: Decision & justification
    decision = make_decision(claim, understanding, image_findings, fusion)
    
    return decision


def run_pipeline(
    paths: DatasetPaths, 
    output_csv_path: Path, 
    force_no_escalation: bool = False,
    disable_requirements: bool = False
) -> int:
    try:
        dataset = load_dataset(paths)
    except DatasetError as error:
        print(f"Input error: {error}", file=sys.stderr)
        return 2

    print(
        f"Loaded {len(dataset.claims)} claims, "
        f"{len(dataset.user_history)} user-history rows, "
        f"{len(dataset.evidence_requirements)} evidence requirement rows."
    )

    output_rows = []
    
    # Process each claim
    for index, claim in enumerate(dataset.claims):
        print(f"Processing row {claim.row_number}/{len(dataset.claims) + 1} (claim_id={claim.claim_id})...")
        try:
            res = process_claim_row(
                claim, 
                list(dataset.user_history), 
                list(dataset.evidence_requirements),
                force_no_escalation=force_no_escalation,
                disable_requirements=disable_requirements
            )
            
            # Map booleans to lowercase string representations for consistency
            evidence_met_str = "true" if res["evidence_standard_met"] else "false"
            valid_image_str = "true" if res["valid_image"] else "false"
            
            output_rows.append({
                "user_id": claim.user_id,
                "image_paths": claim.data.get("image_paths", ""),
                "user_claim": claim.data.get("user_claim", ""),
                "claim_object": claim.data.get("claim_object", ""),
                "evidence_standard_met": evidence_met_str,
                "evidence_standard_met_reason": res["evidence_standard_met_reason"],
                "risk_flags": res["risk_flags"],
                "issue_type": res["issue_type"],
                "object_part": res["object_part"],
                "claim_status": res["claim_status"],
                "claim_status_justification": res["claim_status_justification"],
                "supporting_image_ids": res["supporting_image_ids"],
                "valid_image": valid_image_str,
                "severity": res["severity"]
            })
        except Exception as e:
            # Graceful degradation for a failed row
            print(f"Error processing row {claim.row_number}: {e}", file=sys.stderr)
            output_rows.append({
                "user_id": claim.user_id,
                "image_paths": claim.data.get("image_paths", ""),
                "user_claim": claim.data.get("user_claim", ""),
                "claim_object": claim.data.get("claim_object", ""),
                "evidence_standard_met": "false",
                "evidence_standard_met_reason": f"System error processing row: {str(e)}",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Claim was flagged for manual review due to a system processing failure.",
                "supporting_image_ids": "none",
                "valid_image": "false",
                "severity": "unknown"
            })

    # Write output.csv
    headers = [
        "user_id", "image_paths", "user_claim", "claim_object",
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity"
    ]

    with output_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Predictions written to: {output_csv_path}")
    
    # Save the local model cache
    llm_provider.save_caches()
    
    # Output stats
    print("\n--- Pipeline Run Summary ---")
    print(f"Total model calls (cheap): {llm_provider.STATS['model_calls']['cheap']}")
    print(f"Total model calls (strong): {llm_provider.STATS['model_calls']['strong']}")
    print(f"Total cache hits: {llm_provider.STATS['cache_hits']}")
    print(f"Escalated rows: {llm_provider.STATS['escalations']}")
    print(f"Total images processed: {llm_provider.STATS['images_processed']}")
    print(f"Total input tokens: {llm_provider.STATS['token_usage']['input']}")
    print(f"Total output tokens: {llm_provider.STATS['token_usage']['output']}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the evidence review pipeline.")
    parser.add_argument("--dataset", default="dataset", help="Path to the dataset directory.")
    parser.add_argument(
        "--claims-file",
        default="claims.csv",
        choices=["claims.csv", "sample_claims.csv"],
        help="Claims CSV inside the dataset directory.",
    )
    parser.add_argument(
        "--output",
        default="output.csv",
        help="Path where output predictions will be written."
    )
    parser.add_argument(
        "--no-escalation",
        action="store_true",
        help="Force no model escalation (ablation baseline)."
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    paths = DatasetPaths.from_dataset_dir(dataset_dir, claims_filename=args.claims_file)
    output_path = Path(args.output)
    
    return run_pipeline(
        paths, 
        output_path, 
        force_no_escalation=args.no_escalation,
        disable_requirements=False
    )


if __name__ == "__main__":
    sys.exit(main())
