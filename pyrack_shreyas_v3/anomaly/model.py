from __future__ import annotations

import torch
from torch import nn

from .flow import RealNVPFlow


class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, adjacency: torch.Tensor, temporal_kernel: int = 5) -> None:
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        padding = (temporal_kernel // 2, 0)
        self.temporal = nn.Conv2d(in_channels, out_channels, kernel_size=(temporal_kernel, 1), padding=padding)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = torch.einsum("bctv,vw->bctw", x, self.adjacency)
        x = self.temporal(x)
        return self.act(self.norm(x) + residual)


class PoseSTGEncoder(nn.Module):
    def __init__(self, adjacency: torch.Tensor, in_channels: int = 3, embedding_dim: int = 64) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            STGCNBlock(in_channels, 32, adjacency),
            STGCNBlock(32, 64, adjacency),
            STGCNBlock(64, 128, adjacency),
        )
        self.head = nn.Sequential(
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: [B, T, V, C]. Weight x/y by confidence to reduce unreliable joint impact.
        coords = x[..., :2] * x[..., 2:].clamp(0.0, 1.0)
        x = torch.cat([coords, x[..., 2:]], dim=-1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
        return self.head(x)


class STGNFAnomalyModel(nn.Module):
    def __init__(self, adjacency: torch.Tensor, embedding_dim: int = 64, flow_layers: int = 4) -> None:
        super().__init__()
        self.encoder = PoseSTGEncoder(adjacency, embedding_dim=embedding_dim)
        self.flow = RealNVPFlow(dim=embedding_dim, num_layers=flow_layers, hidden_dim=128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.encoder(x)
        return self.flow.nll(embedding)

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

