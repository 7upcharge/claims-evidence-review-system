import unittest
from pathlib import Path
from code.pipeline.ingestion import ClaimRecord, ImageReference
from code.pipeline.claim_understanding import ClaimUnderstanding, understand_claim
from code.pipeline.fusion import fuse_evidence_and_risks
from code.pipeline.decision import make_decision

from unittest.mock import patch

class MultiPartClaimTests(unittest.TestCase):
    @patch("code.pipeline.claim_understanding.call_text_llm")
    def test_multipart_claims_understanding_and_decision(self, mock_llm):
        mock_llm.return_value = '{"claimed_items": [{"part": "front_bumper", "issue_type": "scratch"}, {"part": "headlight", "issue_type": "broken_part"}], "claim_clarity": "clear", "claim_summary": "User reports front bumper scratch and headlight damage."}'
        # 1. Mock claim record representing user_002 with bumper and headlight claims
        claim = ClaimRecord(
            row_number=2,
            data={
                "user_id": "user_002",
                "claim_object": "car",
                "user_claim": "The front bumper looks damaged and the left headlight also looks affected. Yes, front bumper and left headlight together."
            },
            images=(
                ImageReference(raw_path="img_1.jpg", resolved_path=Path("img_1.jpg"), image_id="img_1", exists=True),
                ImageReference(raw_path="img_2.jpg", resolved_path=Path("img_2.jpg"), image_id="img_2", exists=True)
            )
        )
        
        # 2. Test Claim Understanding extracts both parts
        understanding = understand_claim(claim)
        
        # Check that claimed_items contains both parts
        parts_extracted = [item["part"] for item in understanding.claimed_items]
        self.assertIn("front_bumper", parts_extracted)
        self.assertIn("headlight", parts_extracted)
        
        # 3. Test Fusion handles evidence per part
        # Let's say img_1 shows bumper scratch, img_2 shows nothing (headlight is not visible)
        image_findings = [
            {
                "depicted_object": "car",
                "object_match": True,
                "visible_parts": ["front_bumper"],
                "issue_type": "scratch",
                "issue_part": "front_bumper",
                "issue_confidence": 0.8,
                "image_quality_flags": [],
                "authenticity_flags": []
            },
            {
                "depicted_object": "car",
                "object_match": True,
                "visible_parts": ["hood"],
                "issue_type": "none",
                "issue_part": "none",
                "issue_confidence": 0.9,
                "image_quality_flags": [],
                "authenticity_flags": []
            }
        ]
        
        user_history = [{
            "user_id": "user_002",
            "past_claim_count": "4",
            "accept_claim": "3",
            "manual_review_claim": "1",
            "rejected_claim": "0",
            "last_90_days_claim_count": "2",
            "history_flags": "none"
        }]
        
        evidence_req = [{
            "requirement_id": "REQ_CAR_BODY_PANEL",
            "claim_object": "car",
            "applies_to": "dent or scratch",
            "minimum_image_evidence": "bumper visible"
        }]
        
        fusion = fuse_evidence_and_risks(claim, understanding, image_findings, user_history, evidence_req)
        
        # Since headlight is not visible, it's a mismatch, and manual review should be required
        self.assertTrue(fusion["manual_review_required"])
        self.assertIn("claim_mismatch", fusion["risk_flags"])
        self.assertIn("manual_review_required", fusion["risk_flags"])
        
        # 4. Test Decision aggregates status and generates justification with warning pattern
        decision = make_decision(claim, understanding, image_findings, fusion)
        
        # Overall status should be not_enough_information (since headlight has no evidence and no parts are contradicted)
        self.assertEqual(decision["claim_status"], "not_enough_information")
        self.assertIn("manual_review_required", decision["risk_flags"])
        
        # Justification must mention both bumper (supported/scratch) and headlight (not evaluated/no evidence)
        justification = decision["claim_status_justification"]
        self.assertIn("bumper", justification.lower())
        self.assertIn("headlight", justification.lower())
        self.assertIn("could not be evaluated", justification.lower())

if __name__ == "__main__":
    unittest.main()
