"""Dataset adapter for the extracted MNNIT 16-frame retail clips."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset


LABEL_TO_ID = {"normal": 0, "shoplifting": 1}
ID_TO_LABEL = {0: "normal", 1: "concealment"}


@dataclass(frozen=True)
class ClipRecord:
    path: Path
    label_name: str
    label_id: int


class MNNITFrameDataset(Dataset):
    """One sample per original video, represented by its ordered 16 JPG frames."""

    def __init__(self, root: str | Path, split: str, expected_frames: int = 16):
        self.root = Path(root)
        self.split = str(split)
        self.expected_frames = int(expected_frames)
        if self.split not in {"train", "val", "test"}:
            raise ValueError("split must be one of train, val, test")
        if self.expected_frames != 16:
            raise ValueError("MNNIT_processed contains exactly 16 preselected frames per clip")
        split_root = self.root / self.split
        if not split_root.is_dir():
            raise FileNotFoundError(f"MNNIT split directory does not exist: {split_root}")
        self.records: list[ClipRecord] = []
        for class_name, class_id in LABEL_TO_ID.items():
            class_dir = split_root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"MNNIT class directory does not exist: {class_dir}")
            for clip_dir in sorted(item for item in class_dir.iterdir() if item.is_dir()):
                frames = sorted(clip_dir.glob("*.jpg"))
                if len(frames) != self.expected_frames:
                    raise ValueError(
                        f"Expected {self.expected_frames} JPG frames in {clip_dir}, found {len(frames)}"
                    )
                self.records.append(ClipRecord(clip_dir, class_name, class_id))
        if not self.records:
            raise ValueError(f"No clips found in {split_root}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        frame_paths = sorted(record.path.glob("*.jpg"))
        # Copy decouples images from the context manager and retains RGB order.
        frames = []
        for frame_path in frame_paths:
            with Image.open(frame_path) as image:
                frames.append(image.convert("RGB").copy())
        return {"frames": frames, "labels": record.label_id, "clip_id": record.path.name}


def make_collate_fn(processor):
    """Return a batch function which applies the checkpoint's official normalization."""
    def collate(batch: list[dict]):
        videos = [sample["frames"] for sample in batch]
        # VideoMAEImageProcessor in the installed Transformers release accepts
        # its video sequence as the positional ``images`` argument. Supplying
        # ``videos=`` fails because that keyword belongs to the newer video
        # processor API, not this legacy image processor.
        encoded = processor(videos, return_tensors="pt")
        encoded["labels"] = torch.tensor([sample["labels"] for sample in batch], dtype=torch.long)
        return encoded
    return collate

