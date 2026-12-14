from __future__ import annotations

import numpy as np


def sequence_motion_diagnostics(sequence: np.ndarray) -> dict[str, float]:
    left_wrist = sequence[:, 9, :2]
    right_wrist = sequence[:, 10, :2]
    left_hip = sequence[:, 11, :2]
    right_hip = sequence[:, 12, :2]
    left_shoulder = sequence[:, 5, :2]
    right_shoulder = sequence[:, 6, :2]
    hip_center = (left_hip + right_hip) / 2.0
    shoulder_center = (left_shoulder + right_shoulder) / 2.0
    torso_center = (hip_center + shoulder_center) / 2.0

    left_dist = np.linalg.norm(left_wrist - torso_center, axis=1)
    right_dist = np.linalg.norm(right_wrist - torso_center, axis=1)
    min_dist = np.minimum(left_dist, right_dist)
    near_threshold = 0.75

    approach = float(min_dist[0] - np.min(min_dist)) if len(min_dist) else 0.0
    near_duration = float(np.mean(min_dist < near_threshold)) if len(min_dist) else 0.0
    velocity = np.diff(min_dist) if len(min_dist) > 1 else np.array([], dtype=np.float32)
    cycles = int(np.sum((velocity[:-1] < 0) & (velocity[1:] > 0))) if len(velocity) > 1 else 0

    return {
        "min_wrist_torso_distance": float(np.min(min_dist)) if len(min_dist) else 0.0,
        "mean_wrist_torso_distance": float(np.mean(min_dist)) if len(min_dist) else 0.0,
        "wrist_toward_torso_delta": approach,
        "fraction_frames_wrist_near_torso": near_duration,
        "wrist_approach_withdraw_cycles": cycles,
    }

