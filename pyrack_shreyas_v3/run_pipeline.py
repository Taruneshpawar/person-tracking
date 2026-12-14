"""Track CCTV activity, score recorded candidates, and surface local review requests."""
from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "models" / "rtmpose" / "rtmpose-m.onnx"
DEFAULT_SOURCE = PROJECT_ROOT / "input" / "videomae_demo" / "negative_return_to_shelf.mp4.mp4"
DEFAULT_VIDEOMAE = (PROJECT_ROOT / "models" / "videomae_mnnit_v1-20261104T185742Z-1-001"
                    / "videomae_mnnit_v1")
WINDOW_TITLE = "Unified CCTV Pipeline"
TRACKER_DIR = PROJECT_ROOT.parent / "person tracking"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(TRACKER_DIR) not in sys.path:
    sys.path.insert(0, str(TRACKER_DIR))
# The RTMPose wrapper and drawing utilities live in scripts/pose_anomaly_poc.
# Make scripts an import root so the existing package-relative imports inside
# pose_anomaly_poc (for example draw.py -> .constants) stay valid.
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from phase456 import Config, Phase456Pipeline  # noqa: E402
from phase456.event_overlay import EventOverlay  # noqa: E402
from phase456.event_recorder import EventRecorder  # noqa: E402
from phase456.shelf_zones import ShelfZones  # noqa: E402
from pose_anomaly_poc.draw import draw_coco17_skeleton  # noqa: E402
from pose_anomaly_poc.rtmpose_infer import RTMPoseEstimator  # noqa: E402
from videomae.review import ReviewQueue, start_review_server  # noqa: E402
from videomae.service import ScoringService  # noqa: E402
from videomae.worker import exclusive_lock  # noqa: E402


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def new_output_path(directory: Path, stem: str, suffix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    token = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return directory / f"{stem}_{token}{suffix}"


def local_or_hub_model(model_id):
    path = PROJECT_ROOT / "models" / model_id.rsplit("/", 1)[-1]
    return str(path) if path.is_dir() else model_id


def parse_args():
    parser = argparse.ArgumentParser(description="Unified tracking, pose, and rule-trigger CCTV pipeline.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Video file, RTSP URL, or camera index.")
    parser.add_argument("--runtime-config", help="Optional JSON defaults; explicit command-line options take precedence.")
    parser.add_argument("--camera-id", default="camera_01", help="Metadata camera identifier.")
    shelf_mode = parser.add_mutually_exclusive_group()
    shelf_mode.add_argument("--shelves", help="Calibrated shelf-polygon JSON for manual mode.")
    shelf_mode.add_argument("--auto-shelves", action="store_true", help="Detect shelf polygons without calibration.")
    parser.add_argument("--shelf-refresh-seconds", type=float, default=3600.0,
                        help="Seconds between the starts of automatic shelf scans (default: 3600).")
    parser.add_argument("--shelf-detector-model", default=local_or_hub_model("IDEA-Research/grounding-dino-tiny"),
                        help="Grounding DINO model ID or local model directory.")
    parser.add_argument("--shelf-segmenter-model", default=local_or_hub_model("facebook/sam2.1-hiera-tiny"),
                        help="SAM 2 model ID or local model directory.")
    parser.add_argument("--shelf-device", default="cpu", choices=("cpu", "cuda"),
                        help="Device for automatic shelf scans (default: cpu).")
    parser.add_argument("--shelf-python", help="Optional Python executable with Grounding DINO and SAM 2 dependencies.")
    parser.add_argument("--shelf-cache-dir", type=Path, help="Override the automatic zone cache directory.")
    parser.add_argument("--allow-no-shelves", action="store_true",
                        help="Technical smoke test only; no concealment trigger can occur without shelf zones.")
    parser.add_argument("--shelf-camera", default="default", help="Camera key inside --shelves JSON.")
    parser.add_argument("--trigger-config", help="Phase 4--6 config JSON; defaults are provisional.")
    parser.add_argument("--pose-model", default=str(DEFAULT_MODEL))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--detection-threshold", type=float, default=0.3)
    parser.add_argument("--process-fps", type=float,
                        help="Sample this many frames per second; omit to process every source frame.")
    parser.add_argument("--max-frames", type=int, help="Stop after this many frames.")
    parser.add_argument("--output-video", help="Annotated MP4 path; omitted disables video output.")
    parser.add_argument("--output-jsonl", help="Frame/event telemetry JSONL path.")
    parser.add_argument("--events-dir", help="Directory for raw 5-second-before/after event clips.")
    parser.add_argument("--pre-trigger-seconds", type=float, default=5.0)
    parser.add_argument("--post-trigger-seconds", type=float, default=5.0)
    parser.add_argument("--alert-display-seconds", type=float, default=3.0,
                        help="Seconds to hold the final scored frame after file playback.")
    parser.add_argument("--videomae-python", help="Optional Python executable with requirements-videomae.txt installed.")
    parser.add_argument("--videomae-model", default=str(DEFAULT_VIDEOMAE))
    parser.add_argument("--videomae-device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--review-threshold", type=float, default=0.5,
                        help="VideoMAE concealment threshold. Defaults to the existing 0.50 calibration.")
    parser.add_argument("--review-min-pose-score", type=float, default=0.0,
                        help="Minimum pose evidence score for review, in addition to the VideoMAE threshold.")
    parser.add_argument("--retry-failed-scoring", action="store_true",
                        help="Retry saved events that previously exhausted scoring attempts.")
    parser.add_argument("--scoring-shutdown-seconds", default=120.0, type=float,
                        help="Seconds to let the scorer drain finalized events after the feed ends.")
    parser.add_argument("--review-port", default=0, type=int, help="Loopback review server port; 0 selects a free port.")
    parser.add_argument("--display", action="store_true", help="Display frames. Q stops and R opens local review.")
    args = parser.parse_args()
    if args.runtime_config:
        config_path = Path(args.runtime_config)
        values = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            parser.error("--runtime-config must contain one JSON object")
        actions = {action.dest: action for action in parser._actions}
        allowed = set(actions)
        unknown = set(values) - allowed - {"runtime_config"}
        if unknown:
            parser.error("Unknown runtime-config keys: " + ", ".join(sorted(unknown)))
        overridden_mode = "shelves" if args.auto_shelves else "auto_shelves" if args.shelves else None
        explicit = {token.split("=", 1)[0] for token in sys.argv[1:] if token.startswith("--")}
        for key, value in values.items():
            if key not in {"runtime_config", overridden_mode} and not explicit.intersection(actions[key].option_strings):
                convert = actions[key].type
                setattr(args, key, convert(value) if convert and value is not None else value)
    if args.max_frames is not None and args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    if not 0 < args.detection_threshold <= 1:
        parser.error("--detection-threshold must be in (0, 1]")
    if not all(np.isfinite(v) and v > 0 for v in (args.pre_trigger_seconds, args.post_trigger_seconds)):
        parser.error("pre/post-trigger seconds must be positive")
    if not np.isfinite(args.alert_display_seconds) or args.alert_display_seconds <= 0:
        parser.error("--alert-display-seconds must be positive")
    if args.process_fps is not None and (not np.isfinite(args.process_fps) or args.process_fps <= 0):
        parser.error("--process-fps must be positive")
    if args.auto_shelves and args.shelves:
        parser.error("--auto-shelves and --shelves are mutually exclusive")
    if not np.isfinite(args.shelf_refresh_seconds) or args.shelf_refresh_seconds <= 0:
        parser.error("--shelf-refresh-seconds must be finite and positive")
    if not 0 < args.review_threshold < 1 or not 0 <= args.review_min_pose_score <= 1:
        parser.error("review threshold must be in (0, 1) and minimum pose score in [0, 1]")
    if not np.isfinite(args.scoring_shutdown_seconds) or args.scoring_shutdown_seconds <= 0:
        parser.error("--scoring-shutdown-seconds must be finite and positive")
    if not 0 <= args.review_port <= 65535:
        parser.error("--review-port must be between 0 and 65535")
    return args


def draw_shelves(frame, shelves, auto=False):
    """Show shelf zones so reviewers can understand trigger evidence."""
    labels = []
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, min(0.52, max(0.36, frame.shape[1] / 1550))
    for zone in shelves.zones:
        polygon = zone.polygon.astype(np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon], (0, 190, 0))
        cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
        cv2.polylines(frame, [polygon], True, (0, 230, 0), 2, cv2.LINE_AA)
        x, y = (int(value) for value in polygon[0])
        label = zone.shelf_id
        if zone.confidence is not None:
            label += f" | Detector conf. {zone.confidence:.2f}"
        if auto:
            moments = cv2.moments(zone.polygon)
            if moments["m00"]:
                x = int(moments["m10"] / moments["m00"])
                y = int(moments["m01"] / moments["m00"])
        (width, height), baseline = cv2.getTextSize(label, font, scale, 1)
        x = max(4, min(x - width // 2 if auto else x, frame.shape[1] - width - 4))
        step = height + baseline + 6
        for shift in (0, -1, 1, -2, 2, -3, 3):
            anchor_y = max(height + 4, min(y + shift * step, frame.shape[0] - baseline - 4))
            if all(x + width + 4 < other_x or other_end + 4 < x or abs(anchor_y - other_y) >= step
                   for _, other_x, other_end, other_y in labels):
                break
        labels.append((label, x, x + width, anchor_y))
    for label, x, _, y in labels:
        cv2.putText(frame, label, (x, y), font, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, label, (x, y), font, scale, (0, 230, 0), 1, cv2.LINE_AA)


def draw_result(frame, person, result, config):
    x1, y1, x2, y2 = np.asarray(person["bbox"], dtype=np.int32).tolist()
    colour = (0, 220, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(frame, f"ID {result.pose.person_id}", (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, colour, 2, cv2.LINE_AA)
    if result.pose.pose_valid:
        frame[:] = draw_coco17_skeleton(frame, result.pose.keypoints, bbox=None,
                                        keypoint_threshold=config.confidence_threshold)


def record(camera_id, timestamp, person, result):
    """JSON-safe tracking and pose telemetry."""
    return {
        "camera_id": camera_id,
        "frame_number": result.pose.frame_number,
        "timestamp_sec": timestamp,
        "person_id": result.pose.person_id,
        "bbox": [float(v) for v in person["bbox"]],
        "tracking_confidence": float(person["confidence"]),
        "pose_valid": result.pose.pose_valid,
        "valid_joint_count": result.pose.valid_joint_count,
        "trigger": result.trigger.trigger,
        "trigger_score": result.trigger.evidence_score,
        "trigger_reasons": result.trigger.reasons,
        "trajectory_state": result.trigger.states,
        "trajectory_reasons": result.trigger.trajectory_reasons,
    }


def shelf_telemetry(result, shelves):
    wrists = {}
    for side, joint in (("left", 9), ("right", 10)):
        wrist = result.movement.wrists[side]
        wrists[side] = {
            "xy": result.pose.keypoints[joint, :2].tolist() if wrist.available else None,
            "observation": wrist.shelf_observation if shelves.zones else "UNAVAILABLE",
            "shelf_id": wrist.shelf_id,
        }
    return {
        "status": "ready" if shelves.zones else "pending",
        "wrists": wrists,
        "events": [{"name": event.name, "shelf_id": event.shelf_id}
                   for event in result.movement.events if event.shelf_id is not None],
    }


def stop_requested(review_url, delay=1):
    key = cv2.waitKey(delay) & 0xFF
    if key in (ord("r"), ord("R")):
        webbrowser.open(review_url)
    return key in (ord("q"), ord("Q"))


def main():
    args = parse_args()
    source = parse_source(args.source)
    model_path = Path(args.pose_model)
    if not model_path.exists():
        raise FileNotFoundError(f"RTMPose model not found: {model_path}")
    if isinstance(source, str) and "://" not in source and not Path(source).exists():
        raise FileNotFoundError(f"Input video not found: {source}")

    config = Config.load(args.trigger_config)
    shelves = ShelfZones.load(args.shelves, args.shelf_camera) if args.shelves else ShelfZones()
    if not shelves.zones and not args.auto_shelves and not args.allow_no_shelves:
        raise ValueError("Use --shelves for manual calibration or --auto-shelves for detection. "
                         "Use --allow-no-shelves only for technical smoke tests.")
    output_dir = PROJECT_ROOT / "outputs" / "unified"
    events_dir = Path(args.events_dir).resolve() if args.events_dir else output_dir / "events"
    worker = ScoringService(args, events_dir)
    server = None
    with exclusive_lock(events_dir / ".runner.lock", "A CCTV runner"):
        try:
            worker.start()
            review = ReviewQueue(events_dir / "review.sqlite3")
            server, review_url = start_review_server(review, args.review_port)
            print(f"review_url={review_url} review_db={review.path}", flush=True)
            track(args, source, model_path, config, shelves, output_dir, events_dir, worker, review_url)
        finally:
            worker.close(args.scoring_shutdown_seconds)
            if server is not None:
                server.shutdown()
                server.server_close()


def track(args, source, model_path, config, shelves, output_dir, events_dir, worker, review_url):
    from person_tracking_reid import PersonTracker

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0
    process_fps = min(float(args.process_fps), source_fps) if args.process_fps else source_fps

    video_path = Path(args.output_video) if args.output_video else None
    jsonl_path = Path(args.output_jsonl) if args.output_jsonl else new_output_path(output_dir, "telemetry", ".jsonl")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    if jsonl_path.exists():
        raise FileExistsError(f"Refusing to overwrite telemetry: {jsonl_path}")

    tracker = PersonTracker(fps=process_fps, frame_width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            detection_threshold=args.detection_threshold, device=args.device)
    estimator = RTMPoseEstimator(model_path=model_path, device=args.device,
                                 keypoint_threshold=config.confidence_threshold)
    pipeline = Phase456Pipeline(estimator=estimator, config=config, shelves=shelves)
    overlay = EventOverlay()
    recorder = EventRecorder(events_dir, args.camera_id, process_fps,
                             pre_seconds=args.pre_trigger_seconds,
                             post_seconds=args.post_trigger_seconds, on_update=overlay.recorder_update)
    auto_shelves = None
    live = isinstance(source, int) or "://" in source
    if args.auto_shelves:
        from phase456.auto_shelves import AutoShelves, shelf_cache_path

        cache = shelf_cache_path(args.shelf_cache_dir or output_dir / "shelf_cache", source, args.camera_id,
                                 args.shelf_detector_model, args.shelf_segmenter_model)
        auto_shelves = AutoShelves(shelves, cache, args.shelf_refresh_seconds, args.shelf_detector_model,
                                 args.shelf_segmenter_model, device=args.shelf_device, live=live,
                                 shelf_python=args.shelf_python)
        print(f"auto_shelves cache={cache}")
    writer, frame_number, source_frame_number, last_trigger, previous_active_ids = None, 0, 0, {}, set()
    # The last target-time bucket emitted when downsampling. Keeping an integer
    # bucket avoids the former floating-point boundary test which could skip
    # most frames even when source_fps and process_fps were both 24.
    last_process_bucket = -1
    last_preview = None
    started_at = time.monotonic()
    print(f"source={source} camera={args.camera_id} source_fps={source_fps:.3f} process_fps={process_fps:.3f} shelves={len(shelves.zones)}")
    print(f"telemetry={jsonl_path}")
    print(f"events_dir={events_dir} (raw video; {args.pre_trigger_seconds}s before + {args.post_trigger_seconds}s after)")
    stop_reason = "source_ended"
    try:
        with jsonl_path.open("x", encoding="utf-8") as telemetry:
            while args.max_frames is None or frame_number < args.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                source_timestamp = source_frame_number / source_fps
                source_frame_number += 1
                if auto_shelves is not None:
                    scan_time = time.monotonic() - started_at if live else source_timestamp
                    if auto_shelves.observe(frame, scan_time):
                        pipeline.reset_shelf_evidence()
                # Process every source frame at native rate. When downsampling,
                # process one frame per target-time bucket (for example 24 -> 5)
                # without relying on fragile float comparisons at frame edges.
                if process_fps < source_fps:
                    process_bucket = int(source_timestamp * process_fps + 1e-9)
                    if process_bucket == last_process_bucket:
                        continue
                    last_process_bucket = process_bucket
                shelves.validate_frame(frame)
                timestamp = source_timestamp
                recorder.observe_frame(frame, timestamp)
                worker.check()
                people = tracker.process_frame(frame, frame_number)
                active_ids, annotated = set(), frame.copy()
                draw_shelves(annotated, shelves, auto=args.auto_shelves)
                if auto_shelves is not None and not shelves.zones:
                    cv2.putText(annotated, "Shelf detection pending", (16, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                0.62, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(annotated, "Shelf detection pending", (16, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                0.62, (0, 225, 255), 1, cv2.LINE_AA)
                for person in people:
                    person_id = int(person["stable_id"])
                    active_ids.add(person_id)
                    result = pipeline.process(frame, person_id, person["bbox"], frame_number, timestamp)
                    item = record(args.camera_id, timestamp, person, result)
                    if auto_shelves is not None:
                        item["shelf_detection"] = shelf_telemetry(result, shelves)
                    item["trigger_rising_edge"] = bool(shelves.zones and result.trigger.trigger
                                                       and not last_trigger.get(person_id, False))
                    last_trigger[person_id] = result.trigger.trigger
                    item["event_id"] = None
                    if item["trigger_rising_edge"]:
                        item["event_id"] = recorder.start_event(
                            person_id=person_id,
                            timestamp=timestamp,
                            trigger_score=result.trigger.evidence_score,
                            trigger_reasons=result.trigger.reasons,
                            source=args.source,
                            extra_metadata={
                                "tracking_confidence": float(person["confidence"]),
                                "trigger_bbox": [float(value) for value in person["bbox"]],
                                "trajectory_state": result.trigger.states,
                            },
                        )
                    telemetry.write(json.dumps(item) + "\n")
                    draw_result(annotated, person, result, config)
                    if item["trigger_rising_edge"]:
                        print(f"TRIGGER frame={frame_number} person={person_id} event_id={item['event_id']} "
                              f"pose_evidence={item['trigger_score']:.2f} reasons={result.trigger.reasons}")

                # Clear pose evidence when a tracker ID disappears; expire long-lost IDs.
                for person_id in previous_active_ids - active_ids:
                    pipeline.process(frame, person_id, None, frame_number, timestamp)
                    last_trigger[person_id] = False
                pipeline.expire(timestamp)
                previous_active_ids = active_ids
                telemetry.flush()
                if video_path is not None or args.display:
                    last_preview = annotated.copy()
                overlay.poll()
                overlay.draw(annotated, worker.error)
                if video_path is not None:
                    if writer is None:
                        video_path.parent.mkdir(parents=True, exist_ok=True)
                        if video_path.exists():
                            raise FileExistsError(f"Refusing to overwrite video: {video_path}")
                        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), process_fps,
                                                 (annotated.shape[1], annotated.shape[0]))
                        if not writer.isOpened():
                            raise RuntimeError(f"Could not create output video: {video_path}")
                    writer.write(annotated)
                frame_number += 1
                if args.display:
                    cv2.imshow(WINDOW_TITLE, annotated)
                    if stop_requested(review_url):
                        stop_reason = "user_stopped"
                        break
            else:
                stop_reason = "frame_limit"
    except KeyboardInterrupt:
        stop_reason = "user_stopped"
    finally:
        cap.release()
        if auto_shelves is not None:
            auto_shelves.close()
        recorder.close(stop_reason)
        worker.check()
        worker.close(args.scoring_shutdown_seconds)
        overlay.poll(force=True)
        if last_preview is not None and (overlay.recent or overlay.active):
            overlay.draw(last_preview, worker.error)
            if writer is not None:
                for _ in range(round(args.alert_display_seconds * process_fps)):
                    writer.write(last_preview)
            if args.display and not live and stop_reason != "user_stopped":
                cv2.imshow(WINDOW_TITLE, last_preview)
                deadline = time.monotonic() + args.alert_display_seconds
                while time.monotonic() < deadline:
                    if stop_requested(review_url, delay=50):
                        break
        if writer is not None:
            writer.release()
        if args.display:
            cv2.destroyAllWindows()
    print(f"completed frames={frame_number} telemetry={jsonl_path}")
    if video_path is not None:
        print(f"annotated_video={video_path}")


if __name__ == "__main__":
    main()
