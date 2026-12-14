from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .constants import COCO17_KEYPOINTS, COCO17_SKELETON


def draw_coco17_skeleton(
    image: np.ndarray,
    keypoints: np.ndarray,
    *,
    bbox: np.ndarray | None = None,
    keypoint_threshold: float = 0.3,
) -> np.ndarray:
    """Draw one COCO17 pose on a BGR OpenCV image."""
    canvas = image.copy()
    keypoints = np.asarray(keypoints, dtype=np.float32)

    for start, end in COCO17_SKELETON:
        if keypoints[start, 2] < keypoint_threshold or keypoints[end, 2] < keypoint_threshold:
            continue
        p1 = tuple(np.round(keypoints[start, :2]).astype(int))
        p2 = tuple(np.round(keypoints[end, :2]).astype(int))
        cv2.line(canvas, p1, p2, (0, 220, 255), 2, lineType=cv2.LINE_AA)

    for index, (x_coord, y_coord, score) in enumerate(keypoints):
        if score < keypoint_threshold:
            continue
        center = (int(round(x_coord)), int(round(y_coord)))
        cv2.circle(canvas, center, 3, (40, 255, 80), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(index),
            (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if bbox is not None and np.all(np.isfinite(bbox)):
        x1, y1, x2, y2 = np.round(bbox).astype(int).tolist()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 80, 80), 2)

    return canvas


def draw_pose_labels(image: np.ndarray) -> np.ndarray:
    canvas = image.copy()
    y_coord = 22
    for index, name in enumerate(COCO17_KEYPOINTS):
        cv2.putText(
            canvas,
            f"{index}: {name}",
            (10, y_coord),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y_coord += 17
    return canvas


def save_image(path: str | Path, image: np.ndarray) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        raise RuntimeError(f"Failed to write image: {output}")

