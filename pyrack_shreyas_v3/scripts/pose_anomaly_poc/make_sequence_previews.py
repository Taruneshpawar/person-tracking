from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .video_dataset_poc import VideoRecord, make_preview_clip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create preview clips from saved pose sequences and metadata.")
    parser.add_argument("--poc-dir", required=True, help="Directory containing sequences_raw.npy and metadata.csv.")
    parser.add_argument("--out-subdir", default="previews_by_class")
    parser.add_argument("--mode", choices=["by-class", "first"], default="by-class")
    parser.add_argument("--limit", type=int, default=0, help="Only used with --mode first; 0 means all.")
    parser.add_argument("--keypoint-threshold", type=float, default=0.3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    poc_dir = Path(args.poc_dir)
    sequences = np.load(poc_dir / "sequences_raw.npy")
    with (poc_dir / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if args.mode == "by-class":
        indices: list[int] = []
        seen: set[str] = set()
        for index, row in enumerate(rows):
            class_name = row["class_name"]
            if class_name in seen:
                continue
            seen.add(class_name)
            indices.append(index)
    else:
        limit = args.limit if args.limit > 0 else len(rows)
        indices = list(range(min(limit, len(rows))))

    out_dir = poc_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    for index in indices:
        row = rows[index]
        source = Path(row["source_video"])
        record = VideoRecord(
            split=row["split"],
            file_name=row["file_name"],
            class_id=-1,
            class_name=row["class_name"],
            path=str(source),
            exists=source.is_file(),
            size_bytes=source.stat().st_size if source.is_file() else 0,
        )
        output = out_dir / f"seq_{index:05d}_{row['label']}_{row['class_name']}.mp4"
        make_preview_clip(
            record,
            sequences[index],
            int(row["frame_start"]),
            output,
            keypoint_threshold=args.keypoint_threshold,
        )
        created.append(str(output))

    print("\n".join(created))


if __name__ == "__main__":
    main()

