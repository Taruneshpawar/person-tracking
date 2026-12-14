from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SHOULDERS = (5, 6)
HIPS = (11, 12)


def confident_pair(frame: np.ndarray, pair: tuple[int, int], threshold: float) -> bool:
    return bool(frame[pair[0], 2] >= threshold and frame[pair[1], 2] >= threshold)


def midpoint(frame: np.ndarray, pair: tuple[int, int]) -> np.ndarray:
    return (frame[pair[0], :2] + frame[pair[1], :2]) / 2.0


def confident_bbox(frame: np.ndarray, threshold: float) -> tuple[np.ndarray, float] | None:
    valid = frame[:, 2] >= threshold
    if not np.any(valid):
        return None
    xy = frame[valid, :2]
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    center = (min_xy + max_xy) / 2.0
    scale = float(max(max_xy[1] - min_xy[1], max_xy[0] - min_xy[0], 1.0))
    return center, scale


def normalize_frame(frame: np.ndarray, confidence_threshold: float, eps: float = 1e-6) -> tuple[np.ndarray, str, str]:
    center_method = "confident_joint_bbox"
    scale_method = "confident_joint_bbox_extent"
    bbox_fallback = confident_bbox(frame, confidence_threshold)
    if bbox_fallback is None:
        center = np.zeros(2, dtype=np.float32)
        scale = 1.0
        center_method = "origin_no_confident_joints"
        scale_method = "unit_no_confident_joints"
    else:
        center, scale = bbox_fallback

    hips_ok = confident_pair(frame, HIPS, confidence_threshold)
    shoulders_ok = confident_pair(frame, SHOULDERS, confidence_threshold)

    if hips_ok:
        center = midpoint(frame, HIPS)
        center_method = "hip_midpoint"
    elif shoulders_ok:
        center = midpoint(frame, SHOULDERS)
        center_method = "shoulder_midpoint_fallback"

    if hips_ok and shoulders_ok:
        hip_center = midpoint(frame, HIPS)
        shoulder_center = midpoint(frame, SHOULDERS)
        torso = float(np.linalg.norm(shoulder_center - hip_center))
        if torso > eps:
            scale = torso
            scale_method = "shoulder_midpoint_to_hip_midpoint"
    elif shoulders_ok:
        shoulder_width = float(np.linalg.norm(frame[SHOULDERS[0], :2] - frame[SHOULDERS[1], :2]))
        if shoulder_width > eps:
            scale = shoulder_width
            scale_method = "shoulder_width_fallback"
    elif hips_ok:
        hip_width = float(np.linalg.norm(frame[HIPS[0], :2] - frame[HIPS[1], :2]))
        if hip_width > eps:
            scale = hip_width
            scale_method = "hip_width_fallback"

    scale = max(float(scale), 1.0)
    normalized = frame.astype(np.float32, copy=True)
    normalized[:, :2] = (normalized[:, :2] - center.astype(np.float32)) / scale
    normalized[:, 2] = np.clip(normalized[:, 2], 0.0, 1.0)
    low_confidence = normalized[:, 2] < confidence_threshold
    normalized[low_confidence, :2] = 0.0
    return normalized, center_method, scale_method


def normalize_sequences(raw: np.ndarray, confidence_threshold: float) -> tuple[np.ndarray, Counter, Counter]:
    normalized = np.empty_like(raw, dtype=np.float32)
    center_methods: Counter = Counter()
    scale_methods: Counter = Counter()
    for seq_idx in range(raw.shape[0]):
        for frame_idx in range(raw.shape[1]):
            normalized[seq_idx, frame_idx], center_method, scale_method = normalize_frame(
                raw[seq_idx, frame_idx],
                confidence_threshold,
            )
            center_methods[center_method] += 1
            scale_methods[scale_method] += 1
    return normalized, center_methods, scale_methods


def read_metadata(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_video_level_splits(metadata: list[dict], seed: int) -> list[dict]:
    by_video: dict[str, list[dict]] = defaultdict(list)
    for row in metadata:
        by_video[row["source_video"]].append(row)

    video_rows = []
    for source_video, rows in by_video.items():
        first = rows[0]
        video_rows.append(
            {
                "source_video": source_video,
                "class_name": first["class_name"],
                "original_label": first["label"],
                "number_of_sequences": len(rows),
            }
        )

    normal_by_class: dict[str, list[dict]] = defaultdict(list)
    suspicious: list[dict] = []
    for row in video_rows:
        if row["original_label"] == "normal":
            normal_by_class[row["class_name"]].append(row)
        elif row["original_label"] == "suspicious":
            suspicious.append(row)

    rng = random.Random(seed)
    split_rows: list[dict] = []
    for class_name, rows in sorted(normal_by_class.items()):
        rows = sorted(rows, key=lambda item: item["source_video"])
        rng.shuffle(rows)
        if len(rows) >= 5:
            assignment = ["train", "train", "train", "val", "test_normal"]
        elif len(rows) >= 3:
            assignment = ["train"] * (len(rows) - 2) + ["val", "test_normal"]
        elif len(rows) == 2:
            assignment = ["train", "val"]
        else:
            assignment = ["train"]
        for row, split in zip(rows, assignment):
            split_rows.append({**row, "split": split})

    for row in sorted(suspicious, key=lambda item: item["source_video"]):
        split_rows.append({**row, "split": "test_suspicious"})

    return sorted(split_rows, key=lambda item: (item["split"], item["class_name"], item["source_video"]))


def split_summary(split_rows: list[dict]) -> dict:
    output: dict[str, dict[str, int]] = {}
    for row in split_rows:
        split = row["split"]
        output.setdefault(split, {"videos": 0, "sequences": 0})
        output[split]["videos"] += 1
        output[split]["sequences"] += int(row["number_of_sequences"])
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize raw RTMPose sequences and create video-level splits.")
    parser.add_argument("--poc-dir", default="data/pose_sequences_poc")
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    poc_dir = Path(args.poc_dir)
    raw_path = poc_dir / "sequences_raw.npy"
    normalized_path = poc_dir / "sequences_normalized.npy"
    metadata_path = poc_dir / "metadata.csv"
    split_path = poc_dir / "split_manifest.csv"
    report_path = poc_dir / "normalization_report.json"

    raw = np.load(raw_path).astype(np.float32)
    metadata = read_metadata(metadata_path)
    if raw.shape[0] != len(metadata):
        raise RuntimeError(f"Metadata count {len(metadata)} does not match sequence count {raw.shape[0]}")

    normalized, center_methods, scale_methods = normalize_sequences(raw, args.confidence_threshold)
    split_rows = make_video_level_splits(metadata, args.seed)
    write_csv(
        split_path,
        split_rows,
        ["source_video", "class_name", "original_label", "split", "number_of_sequences"],
    )
    np.save(normalized_path, normalized)

    leakage = 0
    split_by_video = {}
    for row in split_rows:
        source = row["source_video"]
        if source in split_by_video and split_by_video[source] != row["split"]:
            leakage += 1
        split_by_video[source] = row["split"]

    report = {
        "raw_path": str(raw_path),
        "normalized_path": str(normalized_path),
        "metadata_path": str(metadata_path),
        "split_manifest_path": str(split_path),
        "raw_shape": list(raw.shape),
        "normalized_shape": list(normalized.shape),
        "confidence_threshold": args.confidence_threshold,
        "center_root_method": "hip midpoint when both hips confidence >= threshold; shoulder midpoint fallback; confident-joint bbox center fallback",
        "scale_method": "shoulder-midpoint to hip-midpoint torso distance; shoulder width, hip width, then confident-joint bbox extent fallback",
        "confidence_handling": "confidence is preserved as channel 3; low-confidence joints are excluded from center/scale estimation and their normalized x/y are set to 0; training also multiplies x/y by confidence",
        "invalid_rejected_sequence_count": 0,
        "nan_count": int(np.isnan(normalized).sum()),
        "inf_count": int(np.isinf(normalized).sum()),
        "normalized_coordinate_range": {
            "xy_min": float(normalized[:, :, :, :2].min()),
            "xy_max": float(normalized[:, :, :, :2].max()),
            "confidence_min": float(normalized[:, :, :, 2].min()),
            "confidence_max": float(normalized[:, :, :, 2].max()),
        },
        "center_method_counts": dict(center_methods),
        "scale_method_counts": dict(scale_methods),
        "split_summary": split_summary(split_rows),
        "source_video_leakage_count": leakage,
        "seed": args.seed,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
