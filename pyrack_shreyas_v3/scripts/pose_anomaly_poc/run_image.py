from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .draw import draw_coco17_skeleton, save_image
from .rtmpose_infer import RTMPoseEstimator, select_largest_detection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pretrained RTMPose on one image.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--out-dir", default="outputs/image_test", help="Output directory.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, etc.")
    parser.add_argument("--pose2d", default="human", help="MMPose pose2d alias or config name.")
    parser.add_argument("--bbox-threshold", type=float, default=0.3)
    parser.add_argument("--keypoint-threshold", type=float, default=0.3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    estimator = RTMPoseEstimator(
        pose2d=args.pose2d,
        device=args.device,
        bbox_threshold=args.bbox_threshold,
        keypoint_threshold=args.keypoint_threshold,
    )
    detections = estimator.infer(image_path)
    selected = select_largest_detection(detections)

    if selected is None:
        keypoints = np.empty((0, 17, 3), dtype=np.float32)
        annotated = image
    else:
        keypoints = selected.keypoints[None, ...].astype(np.float32)
        annotated = draw_coco17_skeleton(
            image,
            selected.keypoints,
            bbox=selected.bbox,
            keypoint_threshold=args.keypoint_threshold,
        )

    stem = image_path.stem
    annotated_path = out_dir / f"{stem}_rtmpose.jpg"
    keypoint_path = out_dir / f"{stem}_keypoints.npy"
    metadata_path = out_dir / f"{stem}_metadata.json"

    save_image(annotated_path, annotated)
    np.save(keypoint_path, keypoints)
    metadata = {
        "image": str(image_path),
        "pose2d": args.pose2d,
        "device": estimator.device,
        "detections": len(detections),
        "selected_person": selected is not None,
        "keypoint_format": "[x, y, confidence]",
        "keypoint_shape": list(keypoints.shape),
        "annotated_image": str(annotated_path),
        "keypoints_npy": str(keypoint_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

