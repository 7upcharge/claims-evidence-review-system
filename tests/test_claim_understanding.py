from __future__ import annotations

import unittest

from code.pipeline.claim_understanding import understand_claim
from code.pipeline.ingestion import ClaimRecord


class ClaimUnderstandingTests(unittest.TestCase):
    def test_detects_car_part_issue_and_clear_summary(self) -> None:
        claim = self._claim(
            "Customer: The back of the car has a dent now. Mostly the rear bumper area.",
            "car",
        )

        result = understand_claim(claim)

        self.assertEqual(result.claimed_object_part, "rear_bumper")
        self.assertEqual(result.claimed_issue_type, "dent")
        self.assertEqual(result.claim_clarity, "clear")
        self.assertTrue("rear_bumper" in result.claim_summary or "rear bumper" in result.claim_summary)

    def test_marks_uncertain_claim_as_vague(self) -> None:
        claim = self._claim(
            "Customer: I am not sure, but I think the headlight may be cracked.",
            "car",
        )

        result = understand_claim(claim)

        self.assertEqual(result.claimed_object_part, "headlight")
        self.assertEqual(result.claimed_issue_type, "crack")
        self.assertEqual(result.claim_clarity, "vague")

    def test_prefers_later_specific_part_and_ignores_not_there_before(self) -> None:
        claim = self._claim(
            "Customer: The front area looked different. After checking again, "
            "the dent was not there before, but now the headlight may be cracked.",
            "car",
        )

        result = understand_claim(claim)

        self.assertEqual(result.claimed_object_part, "headlight")
        self.assertEqual(result.claimed_issue_type, "crack")

    def test_does_not_match_issue_terms_inside_other_words(self) -> None:
        claim = self._claim(
            "Customer: A small stone hit the windshield while I was driving and now it is cracked.",
            "car",
        )

        result = understand_claim(claim)

        self.assertEqual(result.claimed_object_part, "windshield")
        self.assertEqual(result.claimed_issue_type, "crack")

    def test_uses_closed_unknown_values_for_unrecognized_text(self) -> None:
        claim = self._claim("Customer: Something looks odd after delivery.", "package")

        result = understand_claim(claim)

        self.assertEqual(result.claimed_object_part, "unknown")
        self.assertEqual(result.claimed_issue_type, "unknown")
        self.assertEqual(result.claim_clarity, "vague")

    @staticmethod
    def _claim(text: str, claim_object: str) -> ClaimRecord:
        return ClaimRecord(
            row_number=2,
            data={"user_claim": text, "claim_object": claim_object},
            images=(),
        )


if __name__ == "__main__":
    unittest.main()
