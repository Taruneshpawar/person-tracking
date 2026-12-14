from __future__ import annotations

import argparse
import csv
import signal
import statistics
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from anomaly.diagnostics import sequence_motion_diagnostics
from anomaly.inference import PoseAnomalyInferencer
from anomaly.preprocess import normalize_raw_sequence
from pose_anomaly_poc.draw import draw_coco17_skeleton
from pose_anomaly_poc.rtmpose_infer import RTMPoseEstimator, select_nearest_detection


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def overlay_text(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    output = frame.copy()
    y = 28
    for index, line in enumerate(lines):
        color = (0, 255, 255) if index == 0 else (255, 255, 255)
        cv2.putText(output, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        y += 28
    return output


def smoothed_status(scores: deque[float], threshold: float) -> tuple[float | None, str]:
    if not scores:
        return None, "BUFFERING"
    median_score = float(statistics.median(scores))
    votes = sum(score > threshold for score in scores)
    status = "ANOMALOUS MOTION" if votes >= 2 else "NORMAL"
    return median_score, status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live RTMPose + STG-NF-style pose anomaly demo.")
    parser.add_argument("--source", required=True, help="Webcam index like 0 or video path.")
    parser.add_argument("--checkpoint", default="checkpoints/pose_anomaly/best_model.pth")
    parser.add_argument("--threshold", default="checkpoints/pose_anomaly/threshold.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--inference-stride", type=int, default=5)
    parser.add_argument("--output", default="", help="Optional annotated output video path.")
    parser.add_argument("--log-csv", default="", help="Optional CSV path for live anomaly inference events.")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--no-display", action="store_true", help="Run headless and do not call cv2.imshow.")
    parser.add_argument("--bbox-threshold", type=float, default=0.3)
    parser.add_argument("--keypoint-threshold", type=float, default=0.3)
    return parser.parse_args()


CSV_FIELDS = [
    "timestamp",
    "frame_number",
    "raw_anomaly_score",
    "smoothed_anomaly_score",
    "threshold",
    "prediction",
    "buffer_size",
    "inference_ms",
    "min_wrist_torso_distance",
    "mean_wrist_torso_distance",
    "wrist_toward_torso_delta",
    "fraction_frames_wrist_near_torso",
    "wrist_approach_withdraw_cycles",
]


def main() -> None:
    args = parse_args()
    cap = None
    writer = None
    csv_handle = None
    csv_writer = None
    frame_index = 0
    anomaly_calls = 0
    start_wall = time.perf_counter()
    rtmpose_time = 0.0
    anomaly_time = 0.0
    output_path: Path | None = Path(args.output) if args.output else None
    log_path: Path | None = Path(args.log_csv) if args.log_csv else None
    stop_requested = False

    try:
        def request_stop(signum: int, _frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True
            print(f"Stop requested by signal {signum}; finishing cleanly...")

        signal.signal(signal.SIGINT, request_stop)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, request_stop)

        cap = cv2.VideoCapture(parse_source(args.source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source: {args.source}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps if fps > 0 else 25.0,
                (width, height),
            )

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            csv_handle = log_path.open("w", newline="", encoding="utf-8")
            csv_writer = csv.DictWriter(csv_handle, fieldnames=CSV_FIELDS)
            csv_writer.writeheader()
            csv_handle.flush()

        pose_estimator = RTMPoseEstimator(
            device=args.device,
            bbox_threshold=args.bbox_threshold,
            keypoint_threshold=args.keypoint_threshold,
        )
        anomaly = PoseAnomalyInferencer(args.checkpoint, args.threshold, args.device)

        pose_buffer: deque[np.ndarray] = deque(maxlen=30)
        score_history: deque[float] = deque(maxlen=3)
        previous_center: np.ndarray | None = None
        last_score: float | None = None
        last_raw_score: float | None = None
        last_status = "BUFFERING"
        last_diagnostics: dict[str, float] | None = None
        frames_with_pose = 0

        while True:
            if stop_requested:
                break
            if args.max_frames and frame_index >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            pose_start = time.perf_counter()
            detections = pose_estimator.infer(frame)
            rtmpose_time += time.perf_counter() - pose_start
            selected = select_nearest_detection(detections, previous_center)

            if selected is not None:
                previous_center = selected.center
                frames_with_pose += 1
                pose_buffer.append(selected.keypoints.astype(np.float32))
                annotated = draw_coco17_skeleton(
                    frame,
                    selected.keypoints,
                    bbox=selected.bbox,
                    keypoint_threshold=args.keypoint_threshold,
                )
            else:
                annotated = frame.copy()

            if len(pose_buffer) == 30 and frame_index % args.inference_stride == 0:
                raw_sequence = np.stack(list(pose_buffer)).astype(np.float32)
                normalized_sequence = normalize_raw_sequence(raw_sequence)
                infer_start = time.perf_counter()
                last_raw_score, _, _ = anomaly.score_raw(raw_sequence)
                inference_ms = (time.perf_counter() - infer_start) * 1000.0
                anomaly_time += inference_ms / 1000.0
                anomaly_calls += 1
                score_history.append(last_raw_score)
                last_score, last_status = smoothed_status(score_history, anomaly.threshold)
                last_diagnostics = sequence_motion_diagnostics(normalized_sequence)

                if csv_writer is not None and csv_handle is not None:
                    csv_writer.writerow(
                        {
                            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                            "frame_number": frame_index,
                            "raw_anomaly_score": last_raw_score,
                            "smoothed_anomaly_score": last_score,
                            "threshold": anomaly.threshold,
                            "prediction": last_status,
                            "buffer_size": len(pose_buffer),
                            "inference_ms": inference_ms,
                            **last_diagnostics,
                        }
                    )
                    csv_handle.flush()

            elapsed = max(time.perf_counter() - start_wall, 1e-6)
            overall_fps = (frame_index + 1) / elapsed
            rtmpose_fps = frames_with_pose / rtmpose_time if rtmpose_time > 0 else 0.0
            avg_anomaly_ms = (anomaly_time / anomaly_calls * 1000.0) if anomaly_calls else 0.0
            diagnostics_text = ""
            if last_diagnostics is not None:
                diagnostics_text = f"wrist-torso min: {last_diagnostics['min_wrist_torso_distance']:.2f}"

            raw_text = "n/a" if last_raw_score is None else f"{last_raw_score:.2f}"
            med_text = "n/a" if last_score is None else f"{last_score:.2f}"
            lines = [
                f"POSE STATUS: {last_status}",
                f"score(raw/median): {raw_text} / {med_text}",
                f"threshold: {anomaly.threshold:.2f}",
                f"buffer: {len(pose_buffer)}/30 | stride: {args.inference_stride}",
                f"primary-person demo mode | detections: {len(detections)}",
                f"FPS overall: {overall_fps:.1f} | RTMPose approx FPS: {rtmpose_fps:.1f} | anomaly avg: {avg_anomaly_ms:.1f} ms",
            ]
            if diagnostics_text:
                lines.append(diagnostics_text)
            annotated = overlay_text(annotated, lines)

            if writer is not None:
                writer.write(annotated)
            frame_index += 1

            if not args.no_display:
                cv2.imshow("Piloo AI Pose Anomaly Demo", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Interrupted by Ctrl+C; saving partial results...")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if csv_handle is not None:
            csv_handle.flush()
            csv_handle.close()
        if not args.no_display:
            cv2.destroyAllWindows()

        elapsed = max(time.perf_counter() - start_wall, 1e-6)
        summary = {
            "frames": frame_index,
            "overall_fps": frame_index / elapsed,
            "rtmpose_avg_ms": (rtmpose_time / max(frame_index, 1)) * 1000.0,
            "anomaly_calls": anomaly_calls,
            "anomaly_avg_ms": (anomaly_time / max(anomaly_calls, 1)) * 1000.0,
            "output": str(output_path) if output_path is not None else None,
            "log_csv": str(log_path) if log_path is not None else None,
        }
        print(summary)
        print(f"Frames processed: {frame_index}")
        print(f"Inference events saved: {anomaly_calls}")
        print(f"Annotated video saved to: {output_path if output_path is not None else 'not used'}")
        print(f"Inference log saved to: {log_path if log_path is not None else 'not used'}")


if __name__ == "__main__":
    main()
