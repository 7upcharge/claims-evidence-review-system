from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from code.pipeline.ingestion import ClaimRecord, ImageReference
from code.pipeline.claim_understanding import ClaimUnderstanding
from code.pipeline.fusion import fuse_evidence_and_risks
from code.pipeline.decision import make_decision


class FusionAndDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.claim = ClaimRecord(
            row_number=1,
            data={"user_id": "U123", "claim_object": "car", "user_claim": "The front bumper has a dent."},
            images=(
                ImageReference(raw_path="images/sample/case_001/img_1.jpg", resolved_path=Path("img_1.jpg"), image_id="img_1", exists=True),
            )
        )
        self.understanding = ClaimUnderstanding(
            claimed_object_part="front_bumper",
            claimed_issue_type="dent",
            claim_clarity="clear",
            claim_summary="User reports dent on front_bumper"
        )
        self.user_history_rows = [
            {
                "user_id": "U123",
                "past_claim_count": "1",
                "rejected_claim": "0",
                "last_90_days_claim_count": "0",
                "history_flags": "none"
            }
        ]
        self.evidence_req_rows = [
            {
                "requirement_id": "REQ_1",
                "claim_object": "car",
                "applies_to": "dent or scratch",
                "minimum_image_evidence": "clear photo of panel"
            }
        ]

    def test_fusion_standard_met_with_valid_image(self) -> None:
        image_findings = [
            {
                "depicted_object": "car",
                "object_match": True,
                "visible_parts": ["front_bumper", "headlight"],
                "issue_type": "dent",
                "issue_part": "front_bumper",
                "issue_confidence": 0.8,
                "image_quality_flags": [],
                "authenticity_flags": [],
                "ocr_text_snippet": ""
            }
        ]
        
        result = fuse_evidence_and_risks(
            self.claim, self.understanding, image_findings, self.user_history_rows, self.evidence_req_rows
        )
        
        self.assertTrue(result["evidence_standard_met"])
        self.assertEqual(result["supporting_image_ids"], "img_1")
        self.assertEqual(result["risk_flags"], "none")

    def test_fusion_claim_mismatch_flag(self) -> None:
        # Part claimed is front_bumper, but VLM only sees windshield and hood
        image_findings = [
            {
                "depicted_object": "car",
                "object_match": True,
                "visible_parts": ["windshield", "hood"],
                "issue_type": "none",
                "issue_part": "none",
                "issue_confidence": 0.9,
                "image_quality_flags": [],
                "authenticity_flags": [],
                "ocr_text_snippet": ""
            }
        ]
        
        result = fuse_evidence_and_risks(
            self.claim, self.understanding, image_findings, self.user_history_rows, self.evidence_req_rows
        )
        
        self.assertFalse(result["evidence_standard_met"])
        self.assertIn("claim_mismatch", result["risk_flags"])

    @patch("code.pipeline.decision.call_text_llm")
    def test_high_risk_user_still_gets_supported_decision(self, mock_llm: unittest.mock.MagicMock) -> None:
        # Set up a high-risk user history (5 past claims, 3 rejections, 2 in 90 days)
        high_risk_history = [
            {
                "user_id": "U123",
                "past_claim_count": "5",
                "rejected_claim": "3",
                "last_90_days_claim_count": "2",
                "history_flags": "frequent_claimant"
            }
        ]
        
        # Valid image findings supporting the claim
        image_findings = [
            {
                "depicted_object": "car",
                "object_match": True,
                "visible_parts": ["front_bumper"],
                "issue_type": "dent",
                "issue_part": "front_bumper",
                "issue_confidence": 0.95,
                "image_quality_flags": [],
                "authenticity_flags": [],
                "ocr_text_snippet": ""
            }
        ]
        
        fusion = fuse_evidence_and_risks(
            self.claim, self.understanding, image_findings, high_risk_history, self.evidence_req_rows
        )
        
        # Risk flags should contain user_history_risk and manual_review_required
        self.assertIn("user_history_risk", fusion["risk_flags"])
        self.assertIn("manual_review_required", fusion["risk_flags"])
        self.assertTrue(fusion["evidence_standard_met"])

        # Mock LLM for decision prose
        mock_llm.return_value = '{"evidence_standard_met_reason": "Visual evidence is present.", "claim_status_justification": "Verified dent on front bumper in img_1."}'

        decision = make_decision(self.claim, self.understanding, image_findings, fusion)
        
        # The decision claim_status must still be 'supported'
        self.assertEqual(decision["claim_status"], "supported")
        self.assertIn("user_history_risk", decision["risk_flags"])
        self.assertIn("manual_review_required", decision["risk_flags"])


if __name__ == "__main__":
    unittest.main()
