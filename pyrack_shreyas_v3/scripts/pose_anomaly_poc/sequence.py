from __future__ import annotations

import numpy as np


def empty_pose() -> np.ndarray:
    pose = np.full((17, 3), np.nan, dtype=np.float32)
    pose[:, 2] = 0.0
    return pose


def build_windows(frames: np.ndarray, sequence_length: int = 30, stride: int = 1) -> np.ndarray:
    """Convert frame poses shaped (T, 17, 3) into windows shaped (N, L, 17, 3)."""
    if frames.ndim != 3 or frames.shape[1:] != (17, 3):
        raise ValueError(f"Expected frames with shape (T, 17, 3), got {frames.shape}")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if len(frames) < sequence_length:
        return np.empty((0, sequence_length, 17, 3), dtype=np.float32)

    starts = range(0, len(frames) - sequence_length + 1, stride)
    return np.stack([frames[start : start + sequence_length] for start in starts]).astype(np.float32)

