"""Create a small labelled manifest from the two generated demonstration clips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def inspect_video(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Video metadata is invalid: {path}")
    return {"fps": fps, "frame_count": frames, "duration_seconds": frames / fps,
            "width": width, "height": height}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive", required=True, help="Generated concealment clip.")
    parser.add_argument("--negative", required=True, help="Generated normal/return-to-shelf clip.")
    parser.add_argument("--output", default="videomae/demo_manifest.jsonl")
    args = parser.parse_args()

    records = []
    for label, raw_path in (("concealment", args.positive), ("normal", args.negative)):
        clip = Path(raw_path).resolve()
        if not clip.is_file():
            raise FileNotFoundError(f"Clip not found: {clip}")
        records.append({"clip_path": str(clip), "label": label, "source": "generated_demo",
                        **inspect_video(clip)})
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
    print(f"Created {output} with {len(records)} labelled demonstration clips.")
    for item in records:
        print(f"{item['label']}: {Path(item['clip_path']).name} {item['duration_seconds']:.2f}s "
              f"{item['width']}x{item['height']} @ {item['fps']:.3f} FPS")
    print("This manifest validates I/O only; two clips are not a trainable concealment dataset.")


if __name__ == "__main__":
    main()

