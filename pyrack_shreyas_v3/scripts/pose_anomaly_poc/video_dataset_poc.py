from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .draw import draw_coco17_skeleton
from .rtmpose_infer import PoseDetection, RTMPoseEstimator, select_largest_detection, select_nearest_detection
from .runtime import collect_runtime_info

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".wmv"}

NORMAL_CLASSES = {
    "Clapping",
    "Meet_and_Split",
    "Normal",
    "Sitting",
    "Standing_Still",
    "Walking",
    "Walking_While_Reading_Book",
    "Walking_While_Using_Phone",
}

SUSPICIOUS_CLASSES = {
    "Abuse",
    "Arrest",
    "Arson",
    "Assault",
    "Burglary",
    "Explosion",
    "Fighting",
    "Roadaccidents",
    "Robbery",
    "Shooting",
    "Shoplifting",
    "Stealing",
    "Vandalism",
}

PREFERRED_POC_CLASSES = [
    "Walking",
    "Standing_Still",
    "Sitting",
    "Walking_While_Using_Phone",
    "Shoplifting",
    "Stealing",
]


@dataclass(frozen=True)
class VideoRecord:
    split: str
    file_name: str
    class_id: int
    class_name: str
    path: str
    exists: bool
    size_bytes: int

    @property
    def label(self) -> str:
        return class_to_label(self.class_name)


@dataclass(frozen=True)
class VideoProbe:
    path: str
    readable: bool
    fps: float
    width: int
    height: int
    frame_count: int
    duration_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


def class_to_label(class_name: str) -> str:
    if class_name in NORMAL_CLASSES:
        return "normal"
    if class_name in SUSPICIOUS_CLASSES:
        return "suspicious"
    return "unknown"


def read_label_file(dataset_root: Path) -> dict[int, str]:
    labels: dict[int, str] = {}
    label_path = dataset_root / "lable.txt"
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        name, index = line.split()[:2]
        labels[int(index)] = name
    return labels


def read_manifest(dataset_root: Path, split: str, labels: dict[int, str]) -> list[VideoRecord]:
    records: list[VideoRecord] = []
    manifest = dataset_root / f"{split}.txt"
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        file_name, class_id_text = line.split()[:2]
        class_id = int(class_id_text)
        path = dataset_root / split / file_name
        records.append(
            VideoRecord(
                split=split,
                file_name=file_name,
                class_id=class_id,
                class_name=labels[class_id],
                path=str(path),
                exists=path.is_file(),
                size_bytes=path.stat().st_size if path.is_file() else 0,
            )
        )
    return records


def load_records(dataset_root: Path) -> list[VideoRecord]:
    labels = read_label_file(dataset_root)
    records: list[VideoRecord] = []
    for split in ("train", "valid", "test"):
        records.extend(read_manifest(dataset_root, split, labels))
    return records


def probe_video(path: str | Path) -> VideoProbe:
    video_path = Path(path)
    cap = cv2.VideoCapture(str(video_path))
    readable = cap.isOpened()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = float(frame_count / fps) if fps > 0 else 0.0
    if readable:
        ok, _ = cap.read()
        readable = bool(ok)
    cap.release()
    return VideoProbe(
        path=str(video_path),
        readable=readable,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        duration_sec=duration_sec,
    )


def inspect_dataset(dataset_root: Path, out_dir: Path, *, probe_all: bool = True) -> dict:
    records = load_records(dataset_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_counts = Counter(record.class_name for record in records)
    split_counts = Counter(record.split for record in records)
    extension_counts = Counter(Path(record.path).suffix.lower() for record in records)
    total_size = sum(record.size_bytes for record in records)
    missing = [record for record in records if not record.exists]

    sample_probes: dict[str, dict] = {}
    for class_name in sorted(class_counts):
        record = next((item for item in records if item.class_name == class_name and item.exists), None)
        if record is not None:
            sample_probes[class_name] = probe_video(record.path).to_dict()

    unreadable: list[dict] = []
    if probe_all:
        for record in tqdm(records, desc="Inspecting video headers"):
            if not record.exists:
                continue
            probe = probe_video(record.path)
            if not probe.readable:
                unreadable.append({**asdict(record), **probe.to_dict()})

    structure = {}
    for item in sorted(dataset_root.iterdir(), key=lambda path: path.name.lower()):
        if item.is_dir():
            structure[item.name] = {
                "type": "directory",
                "files": sum(1 for child in item.iterdir() if child.is_file()),
                "dirs": sum(1 for child in item.iterdir() if child.is_dir()),
            }
        else:
            structure[item.name] = {"type": "file", "size_bytes": item.stat().st_size}

    categorization = {
        "normal": sorted([name for name in class_counts if class_to_label(name) == "normal"]),
        "suspicious": sorted([name for name in class_counts if class_to_label(name) == "suspicious"]),
        "unknown": sorted([name for name in class_counts if class_to_label(name) == "unknown"]),
    }

    report = {
        "dataset_root": str(dataset_root),
        "structure": structure,
        "classes": sorted(class_counts),
        "class_counts": dict(sorted(class_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "extension_counts": dict(sorted(extension_counts.items())),
        "total_videos": len(records),
        "total_size_bytes": total_size,
        "total_size_gib": total_size / (1024**3),
        "missing_manifest_files": [asdict(record) for record in missing],
        "sample_video_probes": sample_probes,
        "unreadable_videos": unreadable,
        "categorization": categorization,
    }
    (out_dir / "dataset_inspection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def deterministic_records(records: list[VideoRecord], seed: int) -> list[VideoRecord]:
    def stable_key(record: VideoRecord) -> str:
        digest = hashlib.sha256(f"{seed}|{record.split}|{record.file_name}".encode("utf-8")).hexdigest()
        return digest

    return sorted(records, key=stable_key)


def select_poc_records(
    records: list[VideoRecord],
    classes: list[str],
    videos_per_class: int,
    seed: int,
) -> list[VideoRecord]:
    selected: list[VideoRecord] = []
    for class_name in classes:
        candidates = [record for record in records if record.exists and record.class_name == class_name]
        selected.extend(deterministic_records(candidates, seed)[:videos_per_class])
    return selected


def mean_pose_confidence(detection: PoseDetection) -> float:
    scores = detection.keypoints[:, 2]
    finite = scores[np.isfinite(scores)]
    return float(finite.mean()) if finite.size else 0.0


def fill_short_gaps(frames: list[np.ndarray | None], max_gap: int) -> tuple[list[np.ndarray], int]:
    filled: list[np.ndarray] = []
    interpolated_frames = 0
    index = 0
    while index < len(frames):
        current = frames[index]
        if current is not None:
            filled.append(current)
            index += 1
            continue

        start = index
        while index < len(frames) and frames[index] is None:
            index += 1
        end = index
        gap = end - start
        prev_pose = filled[-1] if filled else None
        next_pose = frames[end] if end < len(frames) else None

        if gap <= max_gap and prev_pose is not None and next_pose is not None:
            for offset in range(1, gap + 1):
                alpha = offset / (gap + 1)
                filled.append(((1.0 - alpha) * prev_pose + alpha * next_pose).astype(np.float32))
                interpolated_frames += 1
        else:
            for _ in range(gap):
                filled.append(np.full((17, 3), np.nan, dtype=np.float32))

    return filled, interpolated_frames


def window_rejection_reason(
    window: np.ndarray,
    valid_flags: list[bool],
    low_conf_flags: list[bool],
    start: int,
    sequence_length: int,
    max_missing_frames: int,
    min_mean_confidence: float,
) -> str | None:
    end = start + sequence_length
    valid_count = sum(valid_flags[start:end])
    missing = sequence_length - valid_count
    if missing > max_missing_frames:
        return "missing_pose"
    if any(low_conf_flags[start:end]):
        mean_conf = float(np.nanmean(window[:, :, 2]))
        if mean_conf < min_mean_confidence:
            return "low_confidence"
    if not np.isfinite(window).all():
        return "missing_pose"
    xy = window[:, :, :2]
    if np.nanmax(xy) <= 0:
        return "invalid_coordinates"
    return None


def process_video(
    record: VideoRecord,
    estimator: RTMPoseEstimator,
    *,
    sequence_length: int,
    stride: int,
    max_missing_frames: int,
    max_interpolate_gap: int,
    min_mean_confidence: float,
    keypoint_threshold: float,
    preview_dir: Path | None = None,
    preview_limit: int = 0,
    preview_sequence_offset: int = 0,
) -> tuple[list[np.ndarray], list[dict], dict]:
    cap = cv2.VideoCapture(record.path)
    if not cap.isOpened():
        return [], [], {"status": "failed", "error": "could_not_open_video", "record": asdict(record)}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    poses: list[np.ndarray | None] = []
    valid_flags: list[bool] = []
    low_conf_flags: list[bool] = []
    selected_bboxes: list[np.ndarray | None] = []
    previous_center: np.ndarray | None = None
    frames_with_no_person = 0
    frames_with_low_confidence = 0
    frames_processed = 0
    max_people_detected = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = estimator.infer(frame)
        max_people_detected = max(max_people_detected, len(detections))
        selected = select_nearest_detection(detections, previous_center)
        if selected is None:
            poses.append(None)
            selected_bboxes.append(None)
            valid_flags.append(False)
            low_conf_flags.append(False)
            frames_with_no_person += 1
        else:
            previous_center = selected.center
            conf = mean_pose_confidence(selected)
            poses.append(selected.keypoints.astype(np.float32))
            selected_bboxes.append(selected.bbox.astype(np.float32))
            valid_flags.append(True)
            low_conf = conf < min_mean_confidence
            low_conf_flags.append(low_conf)
            frames_with_low_confidence += int(low_conf)
        frames_processed += 1

    cap.release()

    if frames_processed < sequence_length:
        return [], [], {
            "status": "skipped",
            "reason": "too_short",
            "record": asdict(record),
            "frames_processed": frames_processed,
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
        }

    filled_poses, interpolated_frames = fill_short_gaps(poses, max_interpolate_gap)
    frame_array = np.stack(filled_poses).astype(np.float32)

    sequences: list[np.ndarray] = []
    metadata: list[dict] = []
    rejected = Counter()
    accepted_windows: list[tuple[int, np.ndarray]] = []

    for start in range(0, frames_processed - sequence_length + 1, stride):
        window = frame_array[start : start + sequence_length]
        reason = window_rejection_reason(
            window,
            valid_flags,
            low_conf_flags,
            start,
            sequence_length,
            max_missing_frames,
            min_mean_confidence,
        )
        if reason is not None:
            rejected[reason] += 1
            continue
        sequences.append(window.astype(np.float32))
        accepted_windows.append((start, window.astype(np.float32)))
        metadata.append(
            {
                "source_video": record.path,
                "split": record.split,
                "file_name": record.file_name,
                "class_name": record.class_name,
                "label": record.label,
                "frame_start": start,
                "frame_end": start + sequence_length - 1,
                "person_id_or_selection_method": "dominant/largest first detection, then nearest bbox center frame-to-frame; no ByteTrack",
                "video_fps": fps,
                "sequence_length": sequence_length,
                "source_width": width,
                "source_height": height,
            }
        )

    preview_paths: list[str] = []
    if preview_dir is not None and preview_limit > 0 and accepted_windows:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for local_index, (start, window) in enumerate(accepted_windows[:preview_limit]):
            sequence_id = preview_sequence_offset + local_index
            preview_path = preview_dir / f"seq_{sequence_id:05d}_{record.label}_{record.class_name}.mp4"
            make_preview_clip(
                record,
                window,
                start,
                preview_path,
                keypoint_threshold=keypoint_threshold,
            )
            preview_paths.append(str(preview_path))

    stats = {
        "status": "processed",
        "record": asdict(record),
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count_header": frame_count,
        "frames_processed": frames_processed,
        "frames_with_no_person": frames_with_no_person,
        "frames_with_low_confidence": frames_with_low_confidence,
        "interpolated_frames": interpolated_frames,
        "max_people_detected": max_people_detected,
        "sequences_generated": len(sequences),
        "rejected_windows": dict(rejected),
        "preview_paths": preview_paths,
    }
    return sequences, metadata, stats


def make_preview_clip(
    record: VideoRecord,
    sequence: np.ndarray,
    frame_start: int,
    output_path: Path,
    *,
    keypoint_threshold: float,
) -> None:
    cap = cv2.VideoCapture(record.path)
    if not cap.isOpened():
        return
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 and math.isfinite(fps) else 25.0,
        (width, height),
    )
    for offset, keypoints in enumerate(sequence):
        ok, frame = cap.read()
        if not ok:
            break
        annotated = draw_coco17_skeleton(frame, keypoints, keypoint_threshold=keypoint_threshold)
        text = f"{record.label.upper()} | {record.class_name} | frame {frame_start + offset}"
        cv2.putText(annotated, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        writer.write(annotated)
    writer.release()
    cap.release()


def write_metadata_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = ["sequence_id", *rows[0].keys()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow({"sequence_id": index, **row})


def verify_sequences(sequences: np.ndarray, metadata_rows: list[dict]) -> dict:
    result = {
        "shape": list(sequences.shape),
        "dtype": str(sequences.dtype),
        "metadata_rows": len(metadata_rows),
        "sequence_metadata_count_match": int(sequences.shape[0]) == len(metadata_rows),
        "finite": bool(np.isfinite(sequences).all()) if sequences.size else True,
        "class_counts": dict(Counter(row["class_name"] for row in metadata_rows)),
        "label_counts": dict(Counter(row["label"] for row in metadata_rows)),
    }
    if sequences.size:
        xy = sequences[:, :, :, :2]
        conf = sequences[:, :, :, 2]
        result.update(
            {
                "xy_min": float(np.min(xy)),
                "xy_max": float(np.max(xy)),
                "confidence_min": float(np.min(conf)),
                "confidence_max": float(np.max(conf)),
                "confidence_mean": float(np.mean(conf)),
            }
        )
    return result


def clip_confidence_channel(sequences: np.ndarray) -> np.ndarray:
    """Keep pixel coordinates raw, but constrain confidence scores to [0, 1]."""
    clipped = sequences.astype(np.float32, copy=True)
    if clipped.size:
        clipped[:, :, :, 2] = np.clip(clipped[:, :, :, 2], 0.0, 1.0)
    return clipped


def run_poc(args: argparse.Namespace) -> None:
    dataset_root = Path(args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"

    inspection = inspect_dataset(dataset_root, out_dir, probe_all=args.probe_all)
    records = load_records(dataset_root)
    available_classes = set(inspection["classes"])
    selected_classes = [class_name for class_name in PREFERRED_POC_CLASSES if class_name in available_classes]
    selected_records = select_poc_records(records, selected_classes, args.videos_per_class, args.seed)

    estimator = RTMPoseEstimator(
        pose2d=args.pose2d,
        device=args.device,
        bbox_threshold=args.bbox_threshold,
        keypoint_threshold=args.keypoint_threshold,
    )
    runtime = collect_runtime_info().to_dict()

    all_sequences: list[np.ndarray] = []
    all_metadata: list[dict] = []
    video_stats: list[dict] = []
    errors: list[dict] = []
    normal_previews = 0
    suspicious_previews = 0

    for record in tqdm(selected_records, desc="Generating RTMPose sequences"):
        try:
            preview_limit = 0
            if record.label == "normal" and normal_previews < args.previews_per_label:
                preview_limit = 1
                normal_previews += 1
            elif record.label == "suspicious" and suspicious_previews < args.previews_per_label:
                preview_limit = 1
                suspicious_previews += 1

            sequences, metadata, stats = process_video(
                record,
                estimator,
                sequence_length=args.sequence_length,
                stride=args.stride,
                max_missing_frames=args.max_missing_frames,
                max_interpolate_gap=args.max_interpolate_gap,
                min_mean_confidence=args.min_mean_confidence,
                keypoint_threshold=args.keypoint_threshold,
                preview_dir=preview_dir,
                preview_limit=preview_limit,
                preview_sequence_offset=len(all_metadata),
            )
            all_sequences.extend(sequences)
            all_metadata.extend(metadata)
            video_stats.append(stats)
        except Exception as exc:
            errors.append({"record": asdict(record), "error": repr(exc)})

    if all_sequences:
        sequences_array = np.stack(all_sequences).astype(np.float32)
    else:
        sequences_array = np.empty((0, args.sequence_length, 17, 3), dtype=np.float32)
    sequences_array = clip_confidence_channel(sequences_array)

    sequences_path = out_dir / "sequences_raw.npy"
    metadata_path = out_dir / "metadata.csv"
    report_path = out_dir / "processing_report.json"
    selected_path = out_dir / "selected_videos.csv"

    np.save(sequences_path, sequences_array)
    write_metadata_csv(metadata_path, all_metadata)
    write_metadata_csv(selected_path, [asdict(record) | {"label": record.label} for record in selected_records])

    verification = verify_sequences(sequences_array, all_metadata)
    processed_successfully = sum(1 for item in video_stats if item.get("status") == "processed" and item.get("sequences_generated", 0) > 0)
    skipped = [item for item in video_stats if item.get("status") == "skipped"]
    failed = [item for item in video_stats if item.get("status") == "failed"]
    rejected_counter = Counter()
    for item in video_stats:
        rejected_counter.update(item.get("rejected_windows", {}))

    report = {
        "dataset_inspection": inspection,
        "selected_classes": selected_classes,
        "videos_selected": len(selected_records),
        "videos_selected_per_class": dict(Counter(record.class_name for record in selected_records)),
        "videos_processed_successfully": processed_successfully,
        "videos_failed": len(failed) + len(errors),
        "videos_skipped": len(skipped),
        "sequences_generated": int(sequences_array.shape[0]),
        "sequence_length": args.sequence_length,
        "stride": args.stride,
        "normal_sequence_count": verification["label_counts"].get("normal", 0),
        "suspicious_sequence_count": verification["label_counts"].get("suspicious", 0),
        "frames_processed": int(sum(item.get("frames_processed", 0) for item in video_stats)),
        "frames_with_no_person": int(sum(item.get("frames_with_no_person", 0) for item in video_stats)),
        "frames_with_low_confidence": int(sum(item.get("frames_with_low_confidence", 0) for item in video_stats)),
        "sequences_rejected_due_to_missing_pose": int(rejected_counter.get("missing_pose", 0)),
        "sequences_rejected_due_to_tracking": int(rejected_counter.get("tracking", 0)),
        "rejected_windows_by_reason": dict(rejected_counter),
        "multiple_person_handling": "dominant/largest detection initially, then nearest bounding-box center across frames; no ByteTrack used",
        "missing_detection_handling": f"interpolate gaps up to {args.max_interpolate_gap} frame(s); reject windows with more than {args.max_missing_frames} missing frame(s) or non-finite keypoints",
        "runtime": runtime,
        "verification": verification,
        "video_stats": video_stats,
        "errors": errors,
        "outputs": {
            "sequences_raw": str(sequences_path),
            "metadata_csv": str(metadata_path),
            "selected_videos_csv": str(selected_path),
            "processing_report_json": str(report_path),
            "preview_dir": str(preview_dir),
            "dataset_inspection_json": str(out_dir / "dataset_inspection.json"),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({
        "sequences_shape": list(sequences_array.shape),
        "sequences_dtype": str(sequences_array.dtype),
        "verification": verification,
        "outputs": report["outputs"],
    }, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect real video dataset and generate small RTMPose POC sequences.")
    parser.add_argument("--dataset", required=True, help="dataset-video-split root.")
    parser.add_argument("--out-dir", default="data/pose_sequences_poc", help="Output directory.")
    parser.add_argument("--videos-per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pose2d", default="human")
    parser.add_argument("--bbox-threshold", type=float, default=0.3)
    parser.add_argument("--keypoint-threshold", type=float, default=0.3)
    parser.add_argument("--min-mean-confidence", type=float, default=0.25)
    parser.add_argument("--max-missing-frames", type=int, default=2)
    parser.add_argument("--max-interpolate-gap", type=int, default=2)
    parser.add_argument("--previews-per-label", type=int, default=3)
    parser.add_argument("--probe-all", action="store_true", help="Probe all videos for readability during inspection.")
    return parser.parse_args()


def main() -> None:
    run_poc(parse_args())


if __name__ == "__main__":
    main()
