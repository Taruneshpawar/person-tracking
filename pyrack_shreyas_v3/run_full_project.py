"""Run tracking, pose, output rendering, and whole-video VideoMAE inference in one command."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import cv2
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
TRACKING_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
VIDEOMAE_PYTHON = PROJECT_ROOT / ".cache" / "videomae-venv" / "Scripts" / "python.exe"
VIDEOMAE_MODEL = (
    PROJECT_ROOT
    / "models"
    / "videomae_mnnit_v1-20261104T185742Z-1-001"
    / "videomae_mnnit_v1"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Input video path")
    parser.add_argument("--output-video", help="Processed output MP4 path")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Concealment probability threshold for a trigger warning")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--process-fps", type=float)
    parser.add_argument("--max-frames", type=int)
    return parser.parse_args()


def resolved_source(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input video not found: {path}")
    return path


def run_checked(command: list[str], cwd: Path, env: dict[str, str]) -> None:
    process = subprocess.run(command, cwd=str(cwd), env=env)
    if process.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {process.returncode}: {' '.join(command)}")


def apply_videomae_overlay(source: Path, telemetry_path: Path, alert_video: Path,
                           concealment_probability: float, threshold: float,
                           process_fps: float | None) -> bool:
    """Rerender tracked boxes in red when whole-video VideoMAE predicts concealment."""
    records_by_frame = {}
    if telemetry_path.is_file():
        for line in telemetry_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            records_by_frame.setdefault(int(record["frame_number"]), []).append(record)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {source}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not source_fps or source_fps <= 0:
        source_fps = 30.0
    effective_fps = min(process_fps, source_fps) if process_fps else source_fps

    ok, first_frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError(f"Source video has no readable frames: {source}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    alert_video.parent.mkdir(parents=True, exist_ok=True)
    if alert_video.exists():
        alert_video.unlink()
    writer = cv2.VideoWriter(
        str(alert_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        effective_fps,
        (first_frame.shape[1], first_frame.shape[0]),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create alert video: {alert_video}")

    source_frame_number = 0
    output_frame_number = 0
    last_process_bucket = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            source_timestamp = source_frame_number / source_fps
            source_frame_number += 1

            if process_fps and effective_fps < source_fps:
                process_bucket = int(source_timestamp * effective_fps + 1e-9)
                if process_bucket == last_process_bucket:
                    continue
                last_process_bucket = process_bucket

            for record in records_by_frame.get(output_frame_number, []):
                bbox = record.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = (int(round(float(value))) for value in bbox)
                person_id = int(record["person_id"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"ID {person_id} | CONCEALMENT {concealment_probability:.3f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = max(0.42, min(0.72, frame.shape[1] / 1800))
                thickness = 2
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, font, scale, thickness
                )
                label_x = max(0, min(x1, frame.shape[1] - text_width - 4))
                label_y = max(text_height + 8, y1 - 8)
                cv2.rectangle(
                    frame,
                    (label_x, label_y - text_height - 8),
                    (label_x + text_width + 8, label_y + baseline),
                    (0, 0, 255),
                    -1,
                )
                cv2.putText(
                    frame,
                    label,
                    (label_x + 4, label_y),
                    font,
                    scale,
                    (255, 255, 255),
                    thickness,
                    cv2.LINE_AA,
                )

            banner = f"TRIGGER WARNING | CONCEALMENT {concealment_probability:.3f}"
            cv2.putText(frame, banner, (16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.55, min(0.82, frame.shape[1] / 1600)),
                        (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(frame, banner, (16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.55, min(0.82, frame.shape[1] / 1600)),
                        (0, 0, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            output_frame_number += 1
    finally:
        capture.release()
        writer.release()
    return output_frame_number > 0


def main() -> int:
    args = parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be in (0, 1)")
    source = resolved_source(args.source)
    output_dir = PROJECT_ROOT / "outputs" / "unified"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output_video:
        output_video = Path(args.output_video)
        if not output_video.is_absolute():
            output_video = PROJECT_ROOT / output_video
    else:
        output_video = output_dir / f"{source.stem}_processed.mp4"
    output_video = output_video.resolve()
    output_video.parent.mkdir(parents=True, exist_ok=True)
    if output_video.exists():
        output_video.unlink()
    previous_alert = output_dir / f"{output_video.stem}_concealment_alert.mp4"
    if previous_alert.exists():
        previous_alert.unlink()

    if not TRACKING_PYTHON.is_file():
        raise FileNotFoundError(f"Tracking Python environment not found: {TRACKING_PYTHON}")
    if not VIDEOMAE_PYTHON.is_file():
        raise FileNotFoundError(f"VideoMAE Python environment not found: {VIDEOMAE_PYTHON}")
    if not VIDEOMAE_MODEL.is_dir():
        raise FileNotFoundError(f"VideoMAE model not found: {VIDEOMAE_MODEL}")

    pipeline_command = [
        str(TRACKING_PYTHON),
        "run_pipeline.py",
        "--source", str(source),
        "--allow-no-shelves",
        "--device", args.device,
        "--videomae-python", str(VIDEOMAE_PYTHON),
        "--output-video", str(output_video),
    ]
    telemetry_path = output_dir / f"{source.stem}_{uuid4().hex}.jsonl"
    pipeline_command.extend(["--output-jsonl", str(telemetry_path)])
    if args.process_fps is not None:
        pipeline_command.extend(["--process-fps", str(args.process_fps)])
    if args.max_frames is not None:
        pipeline_command.extend(["--max-frames", str(args.max_frames)])

    pipeline_env = os.environ.copy()
    pipeline_env["PYTHONPATH"] = str(WORKSPACE_ROOT)
    print(f"\n[1/2] Running tracking and pose: {source}", flush=True)
    run_checked(pipeline_command, PROJECT_ROOT, pipeline_env)
    if not output_video.is_file():
        raise RuntimeError(f"Processed video was not created: {output_video}")

    result_dir = PROJECT_ROOT / "outputs" / "videomae_output"
    manifest_dir = result_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / f"{source.stem}.manifest.jsonl"
    manifest.write_text(
        json.dumps({"clip_path": str(output_video), "label": "unknown"}) + "\n",
        encoding="utf-8",
    )

    inference_command = [
        str(VIDEOMAE_PYTHON),
        "-m",
        "videomae.inference",
        "--manifest", str(manifest),
        "--model", str(VIDEOMAE_MODEL),
        "--device", args.device,
        "--concealment-threshold", str(args.threshold),
        "--output-dir", str(result_dir),
        "--overwrite",
    ]
    print(f"\n[2/2] Running whole-video VideoMAE: {output_video}", flush=True)
    inference_env = os.environ.copy()
    inference_env.pop("PYTHONPATH", None)
    run_checked(inference_command, PROJECT_ROOT, inference_env)

    stem = output_video.stem
    concealment_result = result_dir / "concealment" / f"{stem}.videomae.json"
    normal_result = result_dir / "non-concealment" / f"{stem}.videomae.json"
    result_path = concealment_result if concealment_result.is_file() else normal_result
    if not result_path.is_file():
        raise RuntimeError(f"VideoMAE result JSON was not created: {result_path}")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    probability = float(result["concealment_probability"])
    prediction = str(result["prediction"]).lower()
    summary = {
        "source_video": str(source),
        "processed_video": str(output_video),
        "telemetry": str(telemetry_path),
        "prediction": prediction,
        "concealment_probability": probability,
        "threshold": args.threshold,
        "trigger_warning": prediction == "concealment",
        "videomae_result": str(result_path),
    }
    if summary["trigger_warning"]:
        alert_video = output_dir / f"{stem}_concealment_alert.mp4"
        apply_videomae_overlay(
            source=source,
            telemetry_path=telemetry_path,
            alert_video=alert_video,
            concealment_probability=probability,
            threshold=args.threshold,
            process_fps=args.process_fps,
        )
        summary["alert_video"] = str(alert_video)
    summary_path = result_dir / f"{stem}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nProcessed video: {output_video}", flush=True)
    print(f"VideoMAE result: {result_path}", flush=True)
    print(f"Run summary: {summary_path}", flush=True)
    if summary["trigger_warning"]:
        print("\n" + "=" * 60, flush=True)
        print("TRIGGER WARNING: CONCEALMENT DETECTED", flush=True)
        print(f"Concealment probability: {probability:.4f}", flush=True)
        print(f"Threshold: {args.threshold:.4f}", flush=True)
        print("=" * 60 + "\n", flush=True)
    else:
        print(f"\nNORMAL: no concealment trigger ({probability:.4f} < {args.threshold:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
