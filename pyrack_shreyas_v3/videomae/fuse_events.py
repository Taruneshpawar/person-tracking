"""Apply the shared pose and VideoMAE review policy or fuse saved events in batch."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from videomae.event_io import event_metadata_paths, write_result


def fuse_event(event, model, threshold, min_pose_score=0.0):
    video_score = float(model["concealment_probability"])
    pose_score = float(event.get("trigger_score", 0.0))
    pose_ok = pose_score >= min_pose_score
    video_ok = video_score >= threshold
    final_score = (pose_score + video_score) / 2.0
    decision = "human_review" if pose_ok and video_ok else "continue_monitoring"
    return {
        "purpose": "AI-assisted suspicious concealment event for human verification",
        "event_id": event.get("event_id"),
        "camera_id": event.get("camera_id"),
        "person_id": event.get("person_id"),
        "video_path": event.get("video_path"),
        "status": event.get("status"),
        "pose_trigger_score": pose_score,
        "pose_trigger_reasons": event.get("trigger_reasons", []),
        "videomae_concealment_probability": video_score,
        "videomae_normal_probability": model.get("normal_probability"),
        "videomae_model": model.get("model_name"),
        "calibrated_videomae_threshold": threshold,
        "minimum_pose_trigger_score": min_pose_score,
        "final_candidate_score": final_score,
        "decision": decision,
        "review_status": "pending" if decision == "human_review" else "not_queued",
        "fusion_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "Candidate event only; not a theft determination.",
            "MNNIT baseline has not yet been validated on all concealment and decoy gesture types.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-dir", required=True)
    parser.add_argument("--threshold", type=float, required=True,
                        help="Calibrated VideoMAE concealment threshold.")
    parser.add_argument("--min-pose-score", type=float, default=0.0,
                        help="Minimum strict pose-trigger score (default accepts every recorded trigger).")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    root = Path(args.events_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Events directory does not exist: {root}")
    count = 0
    missing = 0
    for metadata_path in sorted(event_metadata_paths(root)):
        event = json.loads(metadata_path.read_text(encoding="utf-8"))
        if event.get("status") != "complete":
            continue
        videomae_path = metadata_path.with_suffix(".videomae.json")
        if not videomae_path.is_file():
            missing += 1
            continue
        model = json.loads(videomae_path.read_text(encoding="utf-8"))
        fusion = fuse_event(event, model, args.threshold, args.min_pose_score)
        destination = metadata_path.with_suffix(".fusion.json")
        write_result(destination, fusion, overwrite=args.overwrite)
        print(f"{fusion['decision']:20} event={event.get('event_id')} "
              f"score={fusion['final_candidate_score']:.4f} -> {destination}")
        count += 1
    print(f"fused_events={count} completed_events_missing_videomae={missing}")


if __name__ == "__main__":
    main()

