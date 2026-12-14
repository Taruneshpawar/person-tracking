from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .draw import draw_coco17_skeleton
from .rtmpose_infer import RTMPoseEstimator, select_nearest_detection
from .sequence import build_windows, empty_pose


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract selected-person RTMPose keypoint sequences.")
    parser.add_argument("--source", required=True, help="Video path, webcam index like 0, or stream URL.")
    parser.add_argument("--out-dir", default="outputs/video_test", help="Output directory.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, etc.")
    parser.add_argument("--pose2d", default="human", help="MMPose pose2d alias or config name.")
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--bbox-threshold", type=float, default=0.3)
    parser.add_argument("--keypoint-threshold", type=float, default=0.3)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means process all frames.")
    parser.add_argument("--save-annotated-video", action="store_true")
    return parser.parse_args()


def open_capture(source: str) -> cv2.VideoCapture:
    capture_source: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/webcam source: {source}")
    return cap


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_capture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if args.max_frames > 0:
        total_for_progress = min(total_frames, args.max_frames) if total_frames else args.max_frames
    else:
        total_for_progress = total_frames or None

    writer = None
    annotated_video_path = out_dir / "annotated.mp4"

    estimator = RTMPoseEstimator(
        pose2d=args.pose2d,
        device=args.device,
        bbox_threshold=args.bbox_threshold,
        keypoint_threshold=args.keypoint_threshold,
    )

    selected_frames: list[np.ndarray] = []
    valid_mask: list[bool] = []
    previous_center: np.ndarray | None = None
    frame_index = 0

    with tqdm(total=total_for_progress, desc="RTMPose video inference") as progress:
        while True:
            if args.max_frames > 0 and frame_index >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            if writer is None and args.save_annotated_video:
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(annotated_video_path), fourcc, fps or 25.0, (width, height))

            detections = estimator.infer(frame)
            selected = select_nearest_detection(detections, previous_center)

            if selected is None:
                selected_frames.append(empty_pose())
                valid_mask.append(False)
                annotated = frame
            else:
                selected_frames.append(selected.keypoints.astype(np.float32))
                valid_mask.append(True)
                previous_center = selected.center
                annotated = draw_coco17_skeleton(
                    frame,
                    selected.keypoints,
                    bbox=selected.bbox,
                    keypoint_threshold=args.keypoint_threshold,
                )

            if writer is not None:
                writer.write(annotated)

            frame_index += 1
            progress.update(1)

    cap.release()
    if writer is not None:
        writer.release()

    frame_array = np.stack(selected_frames).astype(np.float32) if selected_frames else np.empty((0, 17, 3), dtype=np.float32)
    valid_array = np.asarray(valid_mask, dtype=bool)
    sequence_array = build_windows(frame_array, args.sequence_length, args.stride)

    keypoints_path = out_dir / "selected_keypoints.npy"
    valid_path = out_dir / "valid_mask.npy"
    sequences_path = out_dir / f"sequences_len{args.sequence_length}_stride{args.stride}.npy"
    metadata_path = out_dir / "metadata.json"

    np.save(keypoints_path, frame_array)
    np.save(valid_path, valid_array)
    np.save(sequences_path, sequence_array)

    metadata = {
        "source": args.source,
        "pose2d": args.pose2d,
        "device": estimator.device,
        "selection": "largest bbox on first detection, nearest bbox center after that; no ByteTrack",
        "frames_processed": int(frame_array.shape[0]),
        "valid_selected_frames": int(valid_array.sum()),
        "sequence_length": args.sequence_length,
        "stride": args.stride,
        "keypoint_format": "[x, y, confidence]",
        "selected_keypoints_shape": list(frame_array.shape),
        "sequences_shape": list(sequence_array.shape),
        "selected_keypoints_npy": str(keypoints_path),
        "valid_mask_npy": str(valid_path),
        "sequences_npy": str(sequences_path),
        "annotated_video": str(annotated_video_path) if writer is not None else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

