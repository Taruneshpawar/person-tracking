from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def read_csv_rows(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_split_manifest(path: str | Path) -> dict[str, str]:
    rows = read_csv_rows(path)
    return {row["source_video"]: row["split"] for row in rows}


class PoseSequenceDataset(Dataset):
    def __init__(
        self,
        sequences_path: str | Path,
        metadata_path: str | Path,
        split_manifest_path: str | Path,
        allowed_splits: set[str],
    ) -> None:
        self.sequences = np.load(sequences_path).astype(np.float32)
        self.metadata = read_csv_rows(metadata_path)
        split_by_video = load_split_manifest(split_manifest_path)
        self.indices = [
            index
            for index, row in enumerate(self.metadata)
            if split_by_video[row["source_video"]] in allowed_splits
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        index = self.indices[item]
        return torch.from_numpy(self.sequences[index]), index

