import csv
import sys
from pathlib import Path

# Lists of allowed values as specified in problem_statement.md
ALLOWED_CLAIM_STATUS = {"supported", "contradicted", "not_enough_information"}
ALLOWED_ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", 
    "missing_part", "torn_packaging", "crushed_packaging", 
    "water_damage", "stain", "none", "unknown"
}
ALLOWED_SEVERITY = {"none", "low", "medium", "high", "unknown"}

ALLOWED_RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required"
}

ALLOWED_CAR_PARTS = {
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender", "quarter_panel",
    "body", "unknown"
}
ALLOWED_LAPTOP_PARTS = {
    "screen", "keyboard", "trackpad", "hinge", "lid",
    "corner", "port", "base", "body", "unknown"
}
ALLOWED_PACKAGE_PARTS = {
    "box", "package_corner", "package_side", "seal", "label",
    "contents", "item", "unknown"
}

REQUIRED_HEADERS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
    "issue_type", "object_part", "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity"
]

def validate_csv(output_path: Path, expected_row_count: int = None) -> bool:
    print(f"Validating: {output_path}")
    if not output_path.exists():
        print(f"ERROR: File does not exist at {output_path}")
        return False

    errors = []
    
    with output_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            print("ERROR: CSV file is empty.")
            return False

        # 1. Column header validation
        if len(headers) != len(REQUIRED_HEADERS):
            errors.append(f"Header length mismatch: expected {len(REQUIRED_HEADERS)} columns, got {len(headers)}")
        else:
            for idx, (h_expected, h_got) in enumerate(zip(REQUIRED_HEADERS, headers)):
                if h_expected != h_got:
                    errors.append(f"Header mismatch at column {idx+1}: expected '{h_expected}', got '{h_got}'")

        # 2. Rows validation
        row_count = 0
        for row_idx, row in enumerate(reader, start=2): # 1-based, index 1 is header
            row_count += 1
            if len(row) != len(REQUIRED_HEADERS):
                errors.append(f"Row {row_idx}: expected {len(REQUIRED_HEADERS)} columns, got {len(row)}")
                continue

            # Parse fields
            data = dict(zip(REQUIRED_HEADERS, row))
            
            # Enforce evidence_standard_met (true/false)
            ev_std_met = data["evidence_standard_met"].strip().lower()
            if ev_std_met not in ("true", "false"):
                errors.append(f"Row {row_idx}: evidence_standard_met is '{ev_std_met}', must be 'true' or 'false'")
            
            # Enforce valid_image (true/false)
            val_img = data["valid_image"].strip().lower()
            if val_img not in ("true", "false"):
                errors.append(f"Row {row_idx}: valid_image is '{val_img}', must be 'true' or 'false'")
                
            # Enforce claim_status
            status = data["claim_status"].strip().lower()
            if status not in ALLOWED_CLAIM_STATUS:
                errors.append(f"Row {row_idx}: claim_status is '{status}', must be one of {ALLOWED_CLAIM_STATUS}")

            # Enforce evidence_standard_met=false cannot co-occur with claim_status=supported
            if ev_std_met == "false" and status == "supported":
                errors.append(f"Row {row_idx}: evidence_standard_met=false co-occurs with claim_status=supported (invalid state combination)")

            # Enforce issue_type
            issue = data["issue_type"].strip().lower()
            if issue not in ALLOWED_ISSUE_TYPES:
                errors.append(f"Row {row_idx}: issue_type is '{issue}', must be one of {ALLOWED_ISSUE_TYPES}")

            # Enforce object_part by claim_object
            obj = data["claim_object"].strip().lower()
            part = data["object_part"].strip().lower()
            if obj == "car":
                if part not in ALLOWED_CAR_PARTS:
                    errors.append(f"Row {row_idx}: Car part '{part}' is invalid. Allowed: {ALLOWED_CAR_PARTS}")
            elif obj == "laptop":
                if part not in ALLOWED_LAPTOP_PARTS:
                    errors.append(f"Row {row_idx}: Laptop part '{part}' is invalid. Allowed: {ALLOWED_LAPTOP_PARTS}")
            elif obj == "package":
                if part not in ALLOWED_PACKAGE_PARTS:
                    errors.append(f"Row {row_idx}: Package part '{part}' is invalid. Allowed: {ALLOWED_PACKAGE_PARTS}")
            elif part != "unknown":
                errors.append(f"Row {row_idx}: Unknown claim_object '{obj}' with part '{part}'")

            # Enforce risk_flags
            flags = [f.strip().lower() for f in data["risk_flags"].split(";")]
            for flag in flags:
                if flag not in ALLOWED_RISK_FLAGS:
                    errors.append(f"Row {row_idx}: risk_flags contains invalid flag '{flag}'")

            # Enforce severity
            sev = data["severity"].strip().lower()
            if sev not in ALLOWED_SEVERITY:
                errors.append(f"Row {row_idx}: severity is '{sev}', must be one of {ALLOWED_SEVERITY}")

            # If claim is supported, supporting_image_ids should not be none or empty
            sup_imgs = data["supporting_image_ids"].strip().lower()
            if status == "supported" and (sup_imgs == "none" or not sup_imgs):
                errors.append(f"Row {row_idx}: claim_status is 'supported' but supporting_image_ids is '{sup_imgs}' (must contain visual evidence IDs)")

    # 3. Row count validation
    if expected_row_count is not None and row_count != expected_row_count:
        errors.append(f"Row count mismatch: expected {expected_row_count} rows, got {row_count}")

    if errors:
        print(f"FAIL: {len(errors)} validation errors found:")
        for e in errors[:20]:
            print(f"  - {e}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more errors.")
        return False
    else:
        print("SUCCESS: CSV validation passed with zero errors!")
        print(f"Checked {row_count} rows and all column schema rules.")
        return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate_output.py <path_to_csv> [expected_row_count]")
        sys.exit(1)
        
    csv_file = Path(sys.argv[1])
    expected = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    success = validate_csv(csv_file, expected)
    sys.exit(0 if success else 1)
