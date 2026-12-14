"""Burn final VideoMAE/fusion evidence into an existing annotated session video."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def load_events(events_dir: Path, camera_id: str | None) -> list[dict]:
    events = []
    for metadata_path in sorted(events_dir.rglob("*.json")):
        if metadata_path.name.endswith((".videomae.json", ".fusion.json")):
            continue
        event = json.loads(metadata_path.read_text(encoding="utf-8"))
        if event.get("status") != "complete":
            continue
        if camera_id and event.get("camera_id") != camera_id:
            continue
        fusion_path = metadata_path.with_suffix(".fusion.json")
        video_path = metadata_path.with_suffix(".videomae.json")
        if not fusion_path.is_file() or not video_path.is_file():
            continue
        event["fusion"] = json.loads(fusion_path.read_text(encoding="utf-8"))
        event["videomae"] = json.loads(video_path.read_text(encoding="utf-8"))
        events.append(event)
    return events


def put_text(frame, text: str, x: int, y: int, scale: float, color, thickness: int = 1) -> None:
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_event_overlay(frame, event: dict, timestamp: float) -> None:
    h, w = frame.shape[:2]
    fusion, video = event["fusion"], event["videomae"]
    start = float(event["clip_start_timestamp_sec"])
    end = float(event["clip_end_timestamp_sec"])
    elapsed = max(0.0, min(timestamp - start, end - start))
    decision = str(fusion["decision"])
    color = (0, 0, 255) if decision == "human_review" else (0, 200, 0)
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (min(w - 15, 650), 178), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    put_text(frame, "AI-ASSISTED CONCEALMENT REVIEW", 30, 48, 0.72, (255, 255, 255), 2)
    put_text(frame, f"PERSON {event.get('person_id')} | EVENT WINDOW {elapsed:.1f}s / {end-start:.1f}s", 30, 78, 0.53, (255, 255, 0))
    put_text(frame, f"POSE: strict shelf-to-body trigger | score {float(event.get('trigger_score', 0.0)):.2f}", 30, 105, 0.50, (255, 255, 255))
    put_text(frame, f"VIDEOMAE: concealment {float(video['concealment_probability']) * 100:.1f}%", 30, 131, 0.55, (255, 255, 255), 2)
    put_text(frame, "DECISION: HUMAN REVIEW" if decision == "human_review" else "DECISION: CONTINUE MONITORING",
             30, 161, 0.68, color, 2)
    put_text(frame, "Candidate event only - not a theft determination", 20, h - 18, 0.50, (230, 230, 230))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated-video", required=True, help="Existing video with tracking, pose and shelf overlays.")
    parser.add_argument("--events-dir", required=True)
    parser.add_argument("--output-video", required=True)
    parser.add_argument("--camera-id", help="Optional camera filter.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source, output = Path(args.annotated_video), Path(args.output_video)
    if not source.is_file():
        raise FileNotFoundError(f"Annotated video not found: {source}")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite output video: {output}")
    events = load_events(Path(args.events_dir), args.camera_id)
    if not events:
        raise RuntimeError("No completed events with both .videomae.json and .fusion.json were found.")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open annotated video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output: {output}")
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = index / fps
            for event in events:
                if float(event["clip_start_timestamp_sec"]) <= timestamp <= float(event["clip_end_timestamp_sec"]):
                    draw_event_overlay(frame, event, timestamp)
            writer.write(frame)
            index += 1
    finally:
        cap.release()
        writer.release()
    print(f"Rendered {index} frames at {fps:.3f} FPS.")
    print(f"events_overlaid={len(events)}")
    print(f"output_video={output.resolve()}")


if __name__ == "__main__":
    main()
