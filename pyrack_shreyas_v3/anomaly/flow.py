from __future__ import annotations

import math

import torch
from torch import nn


class CouplingNet(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim * 2),
        )
        self.net[-1].weight.data.zero_()
        self.net[-1].bias.data.zero_()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift, log_scale = self.net(x).chunk(2, dim=-1)
        log_scale = torch.tanh(log_scale) * 2.0
        return shift, log_scale


class RealNVPCoupling(nn.Module):
    def __init__(self, dim: int, mask: torch.Tensor, hidden_dim: int = 128) -> None:
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = CouplingNet(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masked = x * self.mask
        shift, log_scale = self.net(masked)
        inv_mask = 1.0 - self.mask
        y = masked + inv_mask * (x * torch.exp(log_scale) + shift)
        log_det = (inv_mask * log_scale).sum(dim=-1)
        return y, log_det


class RealNVPFlow(nn.Module):
    def __init__(self, dim: int = 64, num_layers: int = 4, hidden_dim: int = 128) -> None:
        super().__init__()
        layers = []
        for index in range(num_layers):
            pattern = [(i + index) % 2 for i in range(dim)]
            mask = torch.tensor(pattern, dtype=torch.float32)
            layers.append(RealNVPCoupling(dim, mask, hidden_dim))
        self.layers = nn.ModuleList(layers)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_det_total = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        z = x
        for layer in self.layers:
            z, log_det = layer(z)
            log_det_total = log_det_total + log_det
        return z, log_det_total

    def nll(self, x: torch.Tensor) -> torch.Tensor:
        z, log_det = self.forward(x)
        base_nll = 0.5 * (z.pow(2).sum(dim=-1) + self.dim * math.log(2.0 * math.pi))
        return base_nll - log_det

