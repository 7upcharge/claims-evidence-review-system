from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


class DatasetError(RuntimeError):
    """Raised when required dataset inputs are unavailable or malformed."""


@dataclass(frozen=True)
class DatasetPaths:
    dataset_dir: Path
    claims_csv: Path
    sample_claims_csv: Path
    user_history_csv: Path
    evidence_requirements_csv: Path
    images_dir: Path

    @classmethod
    def from_dataset_dir(cls, dataset_dir: Path, claims_filename: str = "claims.csv") -> "DatasetPaths":
        dataset_dir = dataset_dir.resolve()
        return cls(
            dataset_dir=dataset_dir,
            claims_csv=dataset_dir / claims_filename,
            sample_claims_csv=dataset_dir / "sample_claims.csv",
            user_history_csv=dataset_dir / "user_history.csv",
            evidence_requirements_csv=dataset_dir / "evidence_requirements.csv",
            images_dir=dataset_dir / "images",
        )


@dataclass(frozen=True)
class ImageReference:
    raw_path: str
    resolved_path: Path
    image_id: str
    exists: bool


@dataclass(frozen=True)
class ClaimRecord:
    row_number: int
    data: dict[str, str]
    images: tuple[ImageReference, ...]

    @property
    def claim_id(self) -> str:
        return self.data.get("claim_id", "")

    @property
    def user_id(self) -> str:
        return self.data.get("user_id", "")


@dataclass(frozen=True)
class Dataset:
    claims: tuple[ClaimRecord, ...]
    user_history: tuple[dict[str, str], ...]
    evidence_requirements: tuple[dict[str, str], ...]


def load_dataset(paths: DatasetPaths) -> Dataset:
    _require_file(paths.claims_csv)
    _require_file(paths.user_history_csv)
    _require_file(paths.evidence_requirements_csv)

    return Dataset(
        claims=tuple(load_claims(paths.claims_csv, paths.images_dir)),
        user_history=tuple(load_csv_rows(paths.user_history_csv)),
        evidence_requirements=tuple(load_csv_rows(paths.evidence_requirements_csv)),
    )


def load_claims(csv_path: Path, images_dir: Path) -> list[ClaimRecord]:
    rows = load_csv_rows(csv_path)
    dataset_dir = images_dir.parent
    claims: list[ClaimRecord] = []
    for index, row in enumerate(rows, start=2):
        images = tuple(resolve_image_paths(row.get("image_paths", ""), dataset_dir))
        claims.append(ClaimRecord(row_number=index, data=row, images=images))
    return claims


def resolve_image_paths(raw_value: str, dataset_dir: Path) -> Iterable[ImageReference]:
    for raw_path in split_semicolon_list(raw_value):
        normalized = raw_path.replace("\\", "/")
        relative = Path(normalized)
        resolved = (dataset_dir / relative).resolve()
        yield ImageReference(
            raw_path=raw_path,
            resolved_path=resolved,
            image_id=relative.stem,
            exists=resolved.is_file(),
        )


def split_semicolon_list(raw_value: str) -> list[str]:
    return [part.strip() for part in raw_value.split(";") if part.strip()]


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    _require_file(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise DatasetError(f"{csv_path} has no header row")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise DatasetError(f"Required file not found: {path}")
