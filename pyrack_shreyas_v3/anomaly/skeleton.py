from __future__ import annotations

import numpy as np
import torch

COCO17_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

COCO17_EDGES = (
    (5, 6),    # shoulders
    (11, 12),  # hips
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (5, 11),
    (6, 12),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
)


def normalized_adjacency(num_nodes: int = 17) -> np.ndarray:
    adjacency = np.eye(num_nodes, dtype=np.float32)
    for start, end in COCO17_EDGES:
        adjacency[start, end] = 1.0
        adjacency[end, start] = 1.0
    degree = adjacency.sum(axis=1)
    inv_sqrt_degree = np.diag(1.0 / np.sqrt(np.maximum(degree, 1e-6)))
    return inv_sqrt_degree @ adjacency @ inv_sqrt_degree


def adjacency_tensor(device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.tensor(normalized_adjacency(), dtype=torch.float32, device=device)

