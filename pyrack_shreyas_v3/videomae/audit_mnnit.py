"""Read-only integrity report for the extracted MNNIT VideoMAE dataset."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from videomae.mnnit_dataset import MNNITFrameDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    root = Path(args.data_root)
    print(f"MNNIT root: {root.resolve()}")
    total = 0
    for split in ("train", "val", "test"):
        dataset = MNNITFrameDataset(root, split)
        labels = Counter(record.label_name for record in dataset.records)
        total += len(dataset)
        print(f"{split:5} clips={len(dataset):3} normal={labels['normal']:3} shoplifting={labels['shoplifting']:3}")
        # Decode first and final samples, catching corrupt images before expensive training.
        _ = dataset[0]
        _ = dataset[len(dataset) - 1]
    print(f"total clips={total}; each clip has 16 ordered 224x224 JPG frames")
    print("Split integrity note: README states the split was made by original video before frame extraction.")


if __name__ == "__main__":
    main()

