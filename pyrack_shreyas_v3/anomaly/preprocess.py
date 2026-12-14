from __future__ import annotations

import numpy as np

from scripts.normalize_pose_sequences import normalize_sequences


CONFIDENCE_THRESHOLD = 0.25


def normalize_raw_sequence(raw_sequence: np.ndarray, confidence_threshold: float = CONFIDENCE_THRESHOLD) -> np.ndarray:
    """Normalize one raw RTMPose sequence with the exact training normalizer."""
    raw_sequence = np.asarray(raw_sequence, dtype=np.float32)
    if raw_sequence.shape != (30, 17, 3):
        raise ValueError(f"Expected raw sequence shape (30, 17, 3), got {raw_sequence.shape}")
    normalized, _, _ = normalize_sequences(raw_sequence[None, ...], confidence_threshold)
    return normalized[0].astype(np.float32)

