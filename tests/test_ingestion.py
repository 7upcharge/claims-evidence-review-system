from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from code.pipeline.ingestion import DatasetPaths, load_dataset, resolve_image_paths, split_semicolon_list


class IngestionTests(unittest.TestCase):
    def test_split_semicolon_list_trims_and_drops_empty_parts(self) -> None:
        self.assertEqual(split_semicolon_list(" a.jpg ; ; b.png; "), ["a.jpg", "b.png"])

    def test_resolve_image_paths_maps_to_dataset_images_and_keeps_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            images_dir = Path(tmp) / "images"
            images_dir.mkdir()
            (images_dir / "ok.jpg").write_bytes(b"not really an image")

            refs = list(resolve_image_paths("images/ok.jpg;images/missing.png", Path(tmp)))

        self.assertEqual([ref.image_id for ref in refs], ["ok", "missing"])
        self.assertEqual([ref.exists for ref in refs], [True, False])

    def test_load_dataset_reads_claims_history_and_requirements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp)
            images_dir = dataset_dir / "images"
            images_dir.mkdir()
            sample_dir = images_dir / "sample" / "case_001"
            sample_dir.mkdir(parents=True)
            (sample_dir / "img1.jpg").write_bytes(b"fake")
            self._write_csv(
                dataset_dir / "claims.csv",
                ["claim_id", "user_id", "image_paths", "user_claim"],
                [["c1", "u1", "images/sample/case_001/img1.jpg;images/sample/case_001/missing.jpg", "screen is cracked"]],
            )
            self._write_csv(dataset_dir / "user_history.csv", ["user_id", "past_claim_count"], [["u1", "2"]])
            self._write_csv(
                dataset_dir / "evidence_requirements.csv",
                ["claim_object", "issue_family", "requirement"],
                [["all", "damage", "clear photo of affected part"]],
            )

            dataset = load_dataset(DatasetPaths.from_dataset_dir(dataset_dir))

        self.assertEqual(len(dataset.claims), 1)
        self.assertEqual(dataset.claims[0].claim_id, "c1")
        self.assertEqual([image.exists for image in dataset.claims[0].images], [True, False])
        self.assertEqual(dataset.user_history[0]["past_claim_count"], "2")
        self.assertEqual(dataset.evidence_requirements[0]["claim_object"], "all")

    @staticmethod
    def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
