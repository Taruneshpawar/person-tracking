"""Adapter between a tracked person box and the Phase 4--6 pose contract."""
from __future__ import annotations

import math
import numpy as np

from .types import Config, PoseResult


class Phase4Pose:
    """Run top-down pose inference and preserve missing joints honestly.

    The upstream tracker owns person IDs. This class only associates returned
    RTMPose keypoints with that supplied ID and validates them for movement.
    """

    def __init__(self, estimator=None, config: Config | None = None):
        self.estimator = estimator
        self.config = config or Config()

    def from_keypoints(self, keypoints, person_id, bbox=None, frame_number=None, timestamp=None):
        """Build a validated PoseResult from full-frame COCO-17 points.

        ``None`` represents a lost person. Low-confidence joints use NaN x/y,
        so downstream geometry never treats an unavailable joint as ``(0, 0)``.
        """
        if timestamp is None or not math.isfinite(float(timestamp)):
            raise ValueError("timestamp must be finite seconds")
        box = None if bbox is None else np.asarray(bbox, dtype=np.float32)
        if box is not None and (box.shape != (4,) or not np.isfinite(box).all()):
            raise ValueError("bbox must be four finite xyxy values or None")
        if keypoints is None:
            return PoseResult(int(person_id), frame_number, float(timestamp), box,
                              np.full((17, 3), np.nan, dtype=np.float32), False, 0)
        points = np.asarray(keypoints, dtype=np.float32)
        if points.shape != (17, 3):
            raise ValueError(f"expected COCO-17 keypoints shaped (17, 3), got {points.shape}")
        if (not np.isfinite(points[:, 2]).all() or (points[:, 2] < 0).any()
                or (points[:, 2] > 1).any()):
            raise ValueError("keypoint confidences must be finite values in [0, 1]")
        valid = np.isfinite(points[:, :2]).all(axis=1) & (points[:, 2] >= self.config.confidence_threshold)
        cleaned = points.copy()
        cleaned[~valid, :2] = np.nan
        count = int(valid.sum())
        return PoseResult(int(person_id), frame_number, float(timestamp), box, cleaned,
                          count >= self.config.min_valid_joints, count)

    def process(self, frame, person_id, bbox, frame_number=None, timestamp=None):
        """Estimate pose for one tracker box; return an invalid pose on loss."""
        if self.estimator is None:
            raise RuntimeError("Phase4Pose requires an RTMPose estimator for bbox inference")
        if bbox is None:
            return self.from_keypoints(None, person_id, None, frame_number, timestamp)
        try:
            detected = self.estimator.infer_on_bbox(frame, bbox)
        except Exception as exc:
            print(f"[pose] person={person_id} frame={frame_number} failed: {exc}")
            return self.from_keypoints(None, person_id, bbox, frame_number, timestamp)
        return self.from_keypoints(None if detected is None else detected.keypoints,
                                   person_id, bbox, frame_number, timestamp)
