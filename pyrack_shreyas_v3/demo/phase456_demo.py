"""Standalone camera/video adapter for interpretable Phase 4-6."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
import math
from pathlib import Path
import signal
import time
import cv2
import numpy as np

from phase456 import Config, Phase456Pipeline
from phase456.shelf_zones import ShelfZone, ShelfZones
from phase456.video_recording import TimedVideoRecorder
from pose_anomaly_poc.draw import draw_coco17_skeleton
from pose_anomaly_poc.rtmpose_infer import RTMPoseEstimator, select_nearest_detection


CSV_FIELDS = ["timestamp", "frame_number", "person_id", "pose_valid", "valid_joint_count", "body_scale"]
for _side in ("left", "right"):
    CSV_FIELDS += [f"{_side}_{name}" for name in (
        "waist_distance", "torso_distance", "head_distance", "velocity",
        "waist_speed", "torso_speed", "shelf_observation", "shelf_id",
        "shelf_stable", "dwell_frames", "dwell_seconds", "movement_state")]
CSV_FIELDS += ["latest_event", "events", "evidence_score", "score_type", "trigger", "trigger_reasons"]
CSV_FIELDS += ["evidence", "trajectory_evidence_score", "trajectory_reasons"]


def log_row(result):
    p, m, t = result.pose, result.movement, result.trigger
    row = dict(timestamp=p.timestamp, frame_number=p.frame_number, person_id=p.person_id,
               pose_valid=p.pose_valid, valid_joint_count=p.valid_joint_count, body_scale=m.body_scale)
    for side, f in m.wrists.items():
        for name in ("waist_distance", "torso_distance", "head_distance", "velocity",
                     "waist_speed", "torso_speed", "shelf_observation", "shelf_id",
                     "shelf_stable", "dwell_frames", "dwell_seconds"):
            row[f"{side}_{name}"] = getattr(f, name)
        row[f"{side}_movement_state"] = t.states[side]
    names = [e.name + (f":{e.shelf_id}" if e.shelf_id else "") for e in m.events]
    row.update(latest_event=names[-1] if names else "", events=";".join(names),
               evidence_score=t.evidence_score, score_type=t.score_type, trigger=t.trigger,
               trigger_reasons=";".join(t.reasons))
    row.update(evidence=json.dumps(t.condition_evidence),
               trajectory_evidence_score=t.trajectory_evidence_score,
               trajectory_reasons=";".join(t.trajectory_reasons))
    return {key: "" if value is None or isinstance(value, float) and not math.isfinite(value) else value
            for key, value in row.items()}


def parse_args():
    parser = argparse.ArgumentParser(description="Piloo Phase 4-6: RTMPose and rule-based shelf-to-body trajectory.")
    parser.add_argument("--source", default="0", help="OpenCV camera index or recorded video path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--shelves", help="Shelf polygon JSON; omit for movement-only testing")
    parser.add_argument("--demo-shelf-half", choices=("left", "right", "top", "bottom"),
                        help="Use half the frame as a demo shelf; overrides --shelves")
    parser.add_argument("--camera", default="default", help="Camera key in shelf configuration")
    parser.add_argument("--config", help="JSON object overriding Config defaults")
    parser.add_argument("--log-csv", help="New CSV path; default is a timestamped outputs/phase456 file")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Stop after this many frames; omitted means unlimited")
    parser.add_argument("--no-save-video", action="store_true",
                        help="Disable automatic annotated MP4 recording")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--bbox-threshold", type=float, default=0.3)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 0:
        parser.error("--max-frames must be nonnegative")
    return args


def make_demo_shelf(half, frame_shape):
    height, width = frame_shape[:2]
    bounds = {
        "left": (0, 0, width / 2, height),
        "right": (width / 2, 0, width, height),
        "top": (0, 0, width, height / 2),
        "bottom": (0, height / 2, width, height),
    }
    x1, y1, x2, y2 = bounds[half]
    polygon = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return ShelfZones([ShelfZone(f"demo_{half}", polygon)], (width, height))


def draw(frame, result, shelves, recent_event, demo_shelf_half=None):
    points = result.pose.keypoints.copy()
    points[~np.isfinite(points).all(axis=1)] = (0, 0, 0)
    canvas = draw_coco17_skeleton(frame, points, bbox=result.pose.bbox)
    for zone in shelves.zones:
        polygon = zone.polygon.astype(np.int32)
        if demo_shelf_half:
            polygon[:, 0] = np.clip(polygon[:, 0], 0, frame.shape[1] - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, frame.shape[0] - 1)
        cv2.polylines(canvas, [polygon], True, (220, 180, 40), 2)
        xy = tuple(zone.polygon[0].astype(int))
        label = zone.shelf_id
        if demo_shelf_half:
            xy = (xy[0] + 8, xy[1] + 24)
            label = f"DEMO SHELF: {demo_shelf_half.upper()}"
        cv2.putText(canvas, label, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 180, 40), 1)
    if demo_shelf_half:
        height, width = frame.shape[:2]
        if demo_shelf_half in ("left", "right"):
            start, end = (width // 2, 0), (width // 2, height - 1)
        else:
            start, end = (0, height // 2), (width - 1, height // 2)
        cv2.line(canvas, start, end, (220, 180, 40), 2)
    t = result.trigger
    lines = [f"Person {result.pose.person_id} | {'POSE VALID' if result.pose.pose_valid else 'POSE LOST'} | joints {result.pose.valid_joint_count}",
             f"{'TRIGGER: SUSPICIOUS POSE TRAJECTORY' if t.trigger else 'NO TRIGGER'} | rule evidence {t.evidence_score:.2f}"]
    for side, f in result.movement.wrists.items():
        def fmt(value):
            return f"{value:.2f}" if math.isfinite(value) else "n/a"
        lines += [f"{side}: waist {fmt(f.waist_distance)} torso {fmt(f.torso_distance)} | {t.states[side]}",
                  f"  shelf {f.shelf_observation} {f.shelf_id or '-'} | stable {f.shelf_stable}"]
    lines.append("Event: " + (recent_event or "-"))
    for side in ("LEFT", "RIGHT"):
        reasons = [reason for reason in t.reasons if reason.startswith(side)]
        lines.append(f"{side} reasons: " + (" | ".join(reasons) or "-"))
    if not shelves.zones:
        lines.append("No shelves configured: movement-only test")
    # A separate bottom band keeps diagnostics clear of the camera image.
    band = np.zeros((len(lines) * 23 + 10, canvas.shape[1], 3), dtype=np.uint8)
    for i, line in enumerate(lines):
        scale = 0.48
        text_width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        if text_width > band.shape[1] - 16:
            scale *= (band.shape[1] - 16) / max(text_width, 1)
        cv2.putText(band, line, (8, 20 + i * 23), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (230, 230, 230), 1, cv2.LINE_AA)
    return np.vstack((canvas, band))


def main():
    args = parse_args()
    cfg = Config.load(args.config)
    if args.demo_shelf_half:
        shelves = ShelfZones()
        message = f"Using generated demo shelf: {args.demo_shelf_half.upper()} half of the current frame."
        if args.shelves:
            message += f" Ignoring --shelves {args.shelves} because --demo-shelf-half takes priority."
        print(message)
    else:
        shelves = ShelfZones.load(args.shelves, args.camera) if args.shelves else ShelfZones()
    source = int(args.source) if args.source.isdigit() else args.source
    session_name = datetime.now(timezone.utc).strftime("phase456_%Y%m%d_%H%M%S_%f")
    output_dir = Path("outputs/phase456")
    log_path = Path(args.log_csv) if args.log_csv else output_dir / f"{session_name}.csv"
    recorder = None
    cap = handle = None
    count = saved = 0
    previous = None
    latest = ""
    stopped = False
    stop_reason = "exception"
    old_handlers = {}

    def stop(_signum, _frame):
        nonlocal stopped, stop_reason
        stopped = True
        stop_reason = "Ctrl+C / console signal"

    try:
        for sig in (signal.SIGINT, getattr(signal, "SIGBREAK", signal.SIGINT)):
            if sig not in old_handlers:
                old_handlers[sig] = signal.signal(sig, stop)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {source}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            if isinstance(source, str):
                raise RuntimeError("Recorded video has no usable FPS; reliable temporal rules require a timebase")
            fps = 30.0
        if isinstance(source, int) and not 1 <= fps <= 120:
            print(f"Unreliable camera FPS {fps}; using 30 FPS only as a spool/single-frame fallback.")
            fps = 30.0
        if not args.no_save_video:
            recorder = TimedVideoRecorder(output_dir, session_name, fps)
        estimator = RTMPoseEstimator(device=args.device, bbox_threshold=args.bbox_threshold,
                                     keypoint_threshold=cfg.confidence_threshold)
        pipeline = Phase456Pipeline(estimator, cfg, shelves)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("x", newline="", encoding="utf-8")
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        handle.flush()
        print(f"Device: {estimator.device} | shelves: {len(shelves.zones)} | log: {log_path}")
        while not stopped:
            if args.max_frames is not None and count >= args.max_frames:
                stop_reason = f"explicit --max-frames {args.max_frames}"
                break
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                stop_reason = "camera read failed / source disconnected" if isinstance(source, int) else "video ended / source read failed"
                break
            timestamp = time.monotonic() if isinstance(source, int) else count / fps
            if count == 0:
                print(f"Frame size: {frame.shape[1]}x{frame.shape[0]}")
            if args.demo_shelf_half and shelves.frame_size != (frame.shape[1], frame.shape[0]):
                generated = make_demo_shelf(args.demo_shelf_half, frame.shape)
                # Keep the ShelfZones instance already shared with Phase 5.
                shelves.zones, shelves.frame_size = generated.zones, generated.frame_size
                pipeline.reset_person(0)
                previous = None
            shelves.validate_frame(frame)
            detections = estimator.infer(frame)
            selected = select_nearest_detection(detections, previous.center if previous else None)
            # Conservative demo continuity guard, not a persistent tracker.
            # Ambiguous close candidates or a large jump restart person 0.
            if selected is not None and previous is not None:
                limit = max(float(np.linalg.norm(previous.bbox[2:] - previous.bbox[:2])) * 0.5, 1.0)
                distances = sorted(float(np.linalg.norm(d.center - previous.center)) for d in detections)
                ambiguous = len(distances) > 1 and distances[1] - distances[0] < limit * 0.2
                if distances[0] > limit or ambiguous:
                    selected = None
            if selected is None:
                pipeline.reset_person(0)
            pose = pipeline.phase4.from_keypoints(
                selected.keypoints if selected else None, 0,
                selected.bbox if selected else None, count, timestamp)
            previous = selected
            result = pipeline.process_pose(pose)
            row = log_row(result)
            writer.writerow(row)
            handle.flush()
            saved += 1
            count += 1
            if row["latest_event"]:
                latest = row["latest_event"]
            if result.trigger.trigger:
                print(f"Frame {pose.frame_number}: SUSPICIOUS POSE TRAJECTORY: {result.trigger.reasons}")
            annotated = None
            if not args.no_display or not args.no_save_video:
                annotated = draw(frame, result, shelves, latest, args.demo_shelf_half)
            if not args.no_save_video:
                # MP4 codecs require even dimensions. Pad rather than crop away
                # any annotation; display this exact same image below.
                h, w = annotated.shape[:2]
                annotated = cv2.copyMakeBorder(annotated, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
                recorder.write(annotated, timestamp)
            if not args.no_display:
                cv2.imshow("Piloo Phase 4-6", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    stop_reason = "Q"
                    break
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
        print("Interrupted; preserving written rows.")
    finally:
        if cap is not None:
            cap.release()
        if handle is not None:
            handle.flush()
            handle.close()
        if not args.no_display:
            cv2.destroyAllWindows()
        if recorder is not None:
            try:
                print("Finalizing video using measured frame timing...")
                recorder.close()
            except Exception as exc:
                print(f"Recording error: {exc}")
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        print(f"Frames processed: {count}\nRows saved: {saved}")
        print(f"Session ended: {stop_reason}")
        print(f"Inference log: {log_path if saved else 'no frame rows saved'}")
        for video_path in recorder.paths if recorder is not None else ():
            print(f"Annotated video saved to: {video_path}")
        if recorder is None or not recorder.paths:
            print("Annotated video: disabled" if args.no_save_video else "Annotated video: no frames recorded")


if __name__ == "__main__":
    main()
