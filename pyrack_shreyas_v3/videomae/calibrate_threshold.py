"""Calibrate a VideoMAE concealment threshold on the held-out validation split.

The test split must remain untouched until after this command has selected a
threshold.  The result is a candidate-review threshold, not a theft decision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from videomae.mnnit_dataset import MNNITFrameDataset, make_collate_fn


def threshold_metrics(probabilities: list[float], labels: list[int], threshold: float) -> dict:
    prediction = [int(score >= threshold) for score in probabilities]
    tp = sum(value == 1 and target == 1 for value, target in zip(prediction, labels))
    fp = sum(value == 1 and target == 0 for value, target in zip(prediction, labels))
    tn = sum(value == 0 and target == 0 for value, target in zip(prediction, labels))
    fn = sum(value == 0 and target == 1 for value, target in zip(prediction, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": round(threshold, 4), "precision": precision, "recall": recall, "f1": f1,
            "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn,
            "flagged_for_review": tp + fp}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-precision", type=float, default=0.80,
                        help="Minimum candidate-review precision to target (default: 0.80).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if not 0 < args.min_precision <= 1:
        parser.error("--min-precision must be in (0, 1]")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is unavailable in this Python environment.")
    from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
    processor = VideoMAEImageProcessor.from_pretrained(args.model)
    model = VideoMAEForVideoClassification.from_pretrained(args.model).to(device_name).eval()
    labels_map = {str(value).strip().lower(): int(key) for key, value in model.config.id2label.items()}
    if set(("normal", "concealment")) - set(labels_map):
        raise ValueError("Checkpoint must define normal and concealment labels.")
    dataset = MNNITFrameDataset(args.data_root, "val")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        collate_fn=make_collate_fn(processor))
    probabilities: list[float] = []
    ground_truth: list[int] = []
    clip_ids: list[str] = []
    with torch.inference_mode():
        offset = 0
        for batch in loader:
            labels = batch.pop("labels")
            batch_size = len(labels)
            batch = {name: value.to(device_name) for name, value in batch.items()}
            scores = torch.softmax(model(**batch).logits, dim=1)[:, labels_map["concealment"]].cpu().tolist()
            probabilities.extend(float(item) for item in scores)
            ground_truth.extend(int(item) for item in labels.tolist())
            clip_ids.extend(dataset.records[offset + index].path.name for index in range(batch_size))
            offset += batch_size
    candidates = [threshold_metrics(probabilities, ground_truth, step / 100) for step in range(5, 100)]
    qualified = [item for item in candidates if item["precision"] >= args.min_precision and item["flagged_for_review"]]
    if qualified:
        selected = max(qualified, key=lambda item: (item["recall"], item["f1"], -item["threshold"]))
        selection_status = "meets_precision_target"
    else:
        selected = max(candidates, key=lambda item: (item["f1"], item["precision"]))
        selection_status = "no_threshold_meets_precision_target"
    samples = [{"clip_id": clip_id, "ground_truth": "concealment" if label else "normal",
                "concealment_probability": probability}
               for clip_id, label, probability in zip(clip_ids, ground_truth, probabilities)]
    result = {
        "purpose": "candidate concealment event for human review",
        "split": "validation",
        "sample_count": len(samples),
        "minimum_precision_target": args.min_precision,
        "selection_status": selection_status,
        "recommended_concealment_threshold": selected["threshold"],
        "recommended_threshold_metrics": selected,
        "threshold_candidates": candidates,
        "samples": samples,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "selection_status", "recommended_concealment_threshold", "recommended_threshold_metrics"
    )}, indent=2))
    print(f"saved_calibration={output.resolve()}")


if __name__ == "__main__":
    main()

