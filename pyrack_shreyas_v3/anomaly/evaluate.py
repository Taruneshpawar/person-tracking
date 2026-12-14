from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import PoseSequenceDataset, load_split_manifest, read_csv_rows
from .diagnostics import sequence_motion_diagnostics
from .metrics import auroc, average_precision, precision_recall_f1
from .model import STGNFAnomalyModel
from .skeleton import adjacency_tensor


@torch.no_grad()
def score_dataset(model: STGNFAnomalyModel, dataset: PoseSequenceDataset, device: torch.device) -> dict[int, float]:
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    scores: dict[int, float] = {}
    model.eval()
    for batch, indices in loader:
        batch = batch.to(device)
        values = model.anomaly_score(batch).detach().cpu().numpy()
        for index, value in zip(indices.numpy().tolist(), values.tolist()):
            scores[int(index)] = float(value)
    return scores


def write_predictions(path: Path, rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_scores(path: Path, normal_scores: np.ndarray, suspicious_scores: np.ndarray, threshold: float) -> None:
    plt.figure(figsize=(8, 5))
    bins = 25
    plt.hist(normal_scores, bins=bins, alpha=0.65, label="normal test", color="#2878b5")
    plt.hist(suspicious_scores, bins=bins, alpha=0.65, label="suspicious test", color="#c82423")
    plt.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label="threshold")
    plt.xlabel("Anomaly score (NLL)")
    plt.ylabel("Sequence count")
    plt.title("Pose Anomaly Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def assert_no_video_leakage(split_manifest_path: Path) -> int:
    rows = read_csv_rows(split_manifest_path)
    seen: dict[str, str] = {}
    leakage = 0
    for row in rows:
        source = row["source_video"]
        split = row["split"]
        if source in seen and seen[source] != split:
            leakage += 1
        seen[source] = split
    return leakage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate compact STG-NF-style pose anomaly model.")
    parser.add_argument("--poc-dir", default="data/pose_sequences_poc")
    parser.add_argument("--checkpoint", default="checkpoints/pose_anomaly/best_model.pth")
    parser.add_argument("--threshold", default="checkpoints/pose_anomaly/threshold.json")
    parser.add_argument("--outputs-dir", default="outputs/pose_anomaly")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    poc_dir = Path(args.poc_dir)
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    sequences_path = poc_dir / "sequences_normalized.npy"
    metadata_path = poc_dir / "metadata.csv"
    split_manifest_path = poc_dir / "split_manifest.csv"
    metadata = read_csv_rows(metadata_path)
    sequences = np.load(sequences_path).astype(np.float32)
    split_by_video = load_split_manifest(split_manifest_path)
    leakage = assert_no_video_leakage(split_manifest_path)
    if leakage:
        raise RuntimeError(f"Source-video leakage detected: {leakage}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    threshold_payload = json.loads(Path(args.threshold).read_text(encoding="utf-8"))
    threshold = float(threshold_payload["threshold"])

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = STGNFAnomalyModel(
        adjacency_tensor(device),
        embedding_dim=int(checkpoint["embedding_dim"]),
        flow_layers=int(checkpoint["flow_layers"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])

    normal_ds = PoseSequenceDataset(sequences_path, metadata_path, split_manifest_path, {"test_normal"})
    suspicious_ds = PoseSequenceDataset(sequences_path, metadata_path, split_manifest_path, {"test_suspicious"})
    all_scores = {}
    all_scores.update(score_dataset(model, normal_ds, device))
    all_scores.update(score_dataset(model, suspicious_ds, device))

    prediction_rows: list[dict] = []
    y_true = []
    y_score = []
    for index, score in sorted(all_scores.items()):
        row = metadata[index]
        group = "suspicious" if split_by_video[row["source_video"]] == "test_suspicious" else "normal"
        prediction = "ANOMALOUS" if score > threshold else "NORMAL"
        diagnostics = sequence_motion_diagnostics(sequences[index])
        prediction_rows.append(
            {
                "sequence_id": row["sequence_id"],
                "source_video": row["source_video"],
                "class_name": row["class_name"],
                "ground_truth_group": group,
                "split": split_by_video[row["source_video"]],
                "anomaly_score": score,
                "threshold": threshold,
                "prediction": prediction,
                **diagnostics,
            }
        )
        y_true.append(1 if group == "suspicious" else 0)
        y_score.append(score)

    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=np.float32)
    y_pred_arr = (y_score_arr > threshold).astype(int)
    normal_scores = y_score_arr[y_true_arr == 0]
    suspicious_scores = y_score_arr[y_true_arr == 1]

    metrics = precision_recall_f1(y_true_arr, y_pred_arr)
    metrics["auroc"] = auroc(y_true_arr, y_score_arr)
    metrics["auprc"] = average_precision(y_true_arr, y_score_arr)

    predictions_path = outputs_dir / "predictions.csv"
    evaluation_path = outputs_dir / "evaluation.json"
    plot_path = outputs_dir / "score_distribution.png"

    write_predictions(predictions_path, prediction_rows)
    plot_scores(plot_path, normal_scores, suspicious_scores, threshold)

    split_rows = read_csv_rows(split_manifest_path)
    split_counts = {}
    for split in ("train", "val", "test_normal", "test_suspicious"):
        videos = [row for row in split_rows if row["split"] == split]
        split_counts[split] = {
            "videos": len(videos),
            "sequences": int(sum(int(row["number_of_sequences"]) for row in videos)),
        }

    evaluation = {
        "threshold": threshold,
        "threshold_method": threshold_payload["method"],
        "mean_normal_anomaly_score": float(np.mean(normal_scores)) if len(normal_scores) else None,
        "median_normal_anomaly_score": float(np.median(normal_scores)) if len(normal_scores) else None,
        "mean_suspicious_anomaly_score": float(np.mean(suspicious_scores)) if len(suspicious_scores) else None,
        "median_suspicious_anomaly_score": float(np.median(suspicious_scores)) if len(suspicious_scores) else None,
        "true_normal_count": int(len(normal_scores)),
        "normal_sequences_flagged_anomalous": int(np.sum((y_true_arr == 0) & (y_pred_arr == 1))),
        "suspicious_sequences_flagged_anomalous": int(np.sum((y_true_arr == 1) & (y_pred_arr == 1))),
        "metrics": metrics,
        "split_counts": split_counts,
        "source_video_leakage_count": leakage,
        "scores_finite": bool(np.isfinite(y_score_arr).all()),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "checkpoint": str(args.checkpoint),
        "threshold_file": str(args.threshold),
        "predictions_csv": str(predictions_path),
        "score_distribution_png": str(plot_path),
        "limitations": [
            "17-keypoint pose can signal unusual motion but cannot prove hand-under-clothing or object concealment.",
            "The POC suspicious labels are broad activity labels, not concealment-specific temporal annotations.",
        ],
    }
    evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()

