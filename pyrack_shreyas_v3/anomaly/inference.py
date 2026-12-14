from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .model import STGNFAnomalyModel
from .preprocess import CONFIDENCE_THRESHOLD, normalize_raw_sequence
from .skeleton import adjacency_tensor


class PoseAnomalyInferencer:
    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/pose_anomaly/best_model.pth",
        threshold_path: str | Path = "checkpoints/pose_anomaly/threshold.json",
        device: str = "auto",
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.checkpoint_path = Path(checkpoint_path)
        self.threshold_path = Path(threshold_path)
        self.threshold_payload = json.loads(self.threshold_path.read_text(encoding="utf-8"))
        self.threshold = float(self.threshold_payload["threshold"])

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model = STGNFAnomalyModel(
            adjacency_tensor(self.device),
            embedding_dim=int(checkpoint["embedding_dim"]),
            flow_layers=int(checkpoint["flow_layers"]),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def score_normalized(self, normalized_sequence: np.ndarray) -> tuple[float, str]:
        normalized_sequence = np.asarray(normalized_sequence, dtype=np.float32)
        if normalized_sequence.shape != (30, 17, 3):
            raise ValueError(f"Expected normalized sequence shape (30, 17, 3), got {normalized_sequence.shape}")
        tensor = torch.from_numpy(normalized_sequence[None, ...]).to(self.device)
        with torch.inference_mode():
            score = float(self.model.anomaly_score(tensor).detach().cpu().item())
        label = "ANOMALOUS" if score > self.threshold else "NORMAL"
        return score, label

    def score_raw(self, raw_sequence: np.ndarray) -> tuple[float, str, np.ndarray]:
        normalized = normalize_raw_sequence(raw_sequence, CONFIDENCE_THRESHOLD)
        score, label = self.score_normalized(normalized)
        return score, label, normalized

