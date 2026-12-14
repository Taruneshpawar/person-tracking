from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .inference import PoseAnomalyInferencer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check inference wrapper reproduces saved predictions.")
    parser.add_argument("--poc-dir", default="data/pose_sequences_poc")
    parser.add_argument("--predictions", default="outputs/pose_anomaly/predictions.csv")
    parser.add_argument("--checkpoint", default="checkpoints/pose_anomaly/best_model.pth")
    parser.add_argument("--threshold", default="checkpoints/pose_anomaly/threshold.json")
    parser.add_argument("--limit", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sequences = np.load(Path(args.poc_dir) / "sequences_normalized.npy")
    with Path(args.predictions).open(newline="", encoding="utf-8") as handle:
        prediction_rows = list(csv.DictReader(handle))
    inferencer = PoseAnomalyInferencer(args.checkpoint, args.threshold)
    max_abs_error = 0.0
    checked = 0
    for row in prediction_rows[: args.limit]:
        sequence_id = int(row["sequence_id"])
        expected = float(row["anomaly_score"])
        score, label = inferencer.score_normalized(sequences[sequence_id])
        max_abs_error = max(max_abs_error, abs(score - expected))
        checked += 1
        print(sequence_id, score, expected, label, row["prediction"])
    print({"checked": checked, "max_abs_error": max_abs_error, "device": str(inferencer.device)})


if __name__ == "__main__":
    main()

