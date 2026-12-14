from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_video_predictions(predictions_path: Path, output_path: Path) -> list[dict]:
    rows = read_rows(predictions_path)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["source_video"]].append(row)

    output_rows: list[dict] = []
    for source_video, video_rows in sorted(grouped.items()):
        scores = np.asarray([float(row["anomaly_score"]) for row in video_rows], dtype=np.float32)
        threshold = float(video_rows[0]["threshold"])
        above = scores > threshold
        output_rows.append(
            {
                "source_video": source_video,
                "class_name": video_rows[0]["class_name"],
                "ground_truth_group": video_rows[0]["ground_truth_group"],
                "split": video_rows[0]["split"],
                "num_sequences": int(len(video_rows)),
                "mean_anomaly_score": float(np.mean(scores)),
                "median_anomaly_score": float(np.median(scores)),
                "max_anomaly_score": float(np.max(scores)),
                "p90_anomaly_score": float(np.percentile(scores, 90)),
                "percent_sequences_above_threshold": float(np.mean(above) * 100.0),
                "threshold": threshold,
                "video_prediction": "ANOMALOUS" if np.mean(above) >= 0.5 else "NORMAL",
            }
        )
    write_rows(output_path, output_rows)
    return output_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate sequence predictions to source-video level.")
    parser.add_argument("--predictions", default="outputs/pose_anomaly/predictions.csv")
    parser.add_argument("--output", default="outputs/pose_anomaly/video_level_predictions.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = aggregate_video_predictions(Path(args.predictions), Path(args.output))
    normal = [row for row in rows if row["ground_truth_group"] == "normal"]
    suspicious = [row for row in rows if row["ground_truth_group"] == "suspicious"]
    print(f"saved={args.output}")
    print(f"normal_videos={len(normal)} suspicious_videos={len(suspicious)}")
    if normal:
        print("normal mean video score", float(np.mean([row["mean_anomaly_score"] for row in normal])))
        print("normal mean % above threshold", float(np.mean([row["percent_sequences_above_threshold"] for row in normal])))
    if suspicious:
        print("suspicious mean video score", float(np.mean([row["mean_anomaly_score"] for row in suspicious])))
        print("suspicious mean % above threshold", float(np.mean([row["percent_sequences_above_threshold"] for row in suspicious])))


if __name__ == "__main__":
    main()

