from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetCheck:
    dataset_dir: str
    exists: bool
    train_dir: bool
    val_dir: bool
    annotations_dir: bool
    train_annotations: bool
    val_annotations: bool
    train_images: int
    val_images: int

    @property
    def ok(self) -> bool:
        return all(
            [
                self.exists,
                self.train_dir,
                self.val_dir,
                self.annotations_dir,
                self.train_annotations,
                self.val_annotations,
                self.train_images > 0,
                self.val_images > 0,
            ]
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["ok"] = self.ok
        return data


def count_images(path: Path) -> int:
    if not path.is_dir():
        return 0
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in suffixes)


def check_dataset(dataset_dir: str | Path) -> DatasetCheck:
    root = Path(dataset_dir)
    train = root / "train"
    val = root / "val"
    annotations = root / "annotations"

    return DatasetCheck(
        dataset_dir=str(root),
        exists=root.exists(),
        train_dir=train.is_dir(),
        val_dir=val.is_dir(),
        annotations_dir=annotations.is_dir(),
        train_annotations=(annotations / "person_keypoints_train2017.json").is_file(),
        val_annotations=(annotations / "person_keypoints_val2017.json").is_file(),
        train_images=count_images(train),
        val_images=count_images(val),
    )

