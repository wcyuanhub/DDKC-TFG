# -*- coding: utf-8 -*-
"""
Pure-PyTorch B-spline KAN layer without matplotlib or device-string bugs.
Vectorized Cox-de Boor recursion works seamlessly on CPU, MPS, and CUDA.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BSplineKANLayer(nn.Module):
    """Single Kolmogorov-Arnold layer: SiLU residual + B-spline basis combination."""

    def __init__(self, in_dim: int, out_dim: int, grid_size: int = 5,
                 spline_order: int = 3, grid_range=(0.0, 1.0)):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.num_basis = grid_size + spline_order

        step = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * step
            + grid_range[0]
        )
        self.register_buffer("grid", grid.unsqueeze(0).expand(in_dim, -1).contiguous())  # [in_dim, G+2k+1]

        self.base_act = nn.SiLU()
        self.base_weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.spline_weight = nn.Parameter(torch.empty(out_dim, in_dim * self.num_basis))

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.05)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Compute B-spline bases via Cox-de Boor recursion. x: [N, in_dim] -> [N, in_dim, num_basis]."""
        grid = self.grid  # [in_dim, G+2k+1]
        x_exp = x.unsqueeze(-1)  # [N, in_dim, 1]
        bases = ((x_exp >= grid[:, :-1]) & (x_exp < grid[:, 1:])).to(x.dtype)

        for k in range(1, self.spline_order + 1):
            denom_left = (grid[:, k:-1] - grid[:, : -(k + 1)]).clamp(min=1e-8)
            denom_right = (grid[:, k + 1 :] - grid[:, 1:(-k)]).clamp(min=1e-8)
            left = (x_exp - grid[:, : -(k + 1)]) / denom_left * bases[:, :, :-1]
            right = (grid[:, k + 1 :] - x_exp) / denom_right * bases[:, :, 1:]
            bases = left + right
        return bases.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(self.base_act(x), self.base_weight)
        spline_bases = self.b_splines(x).reshape(x.shape[0], -1)
        spline_out = F.linear(spline_bases, self.spline_weight)
        return base_out + spline_out


class BSplineKAN(nn.Module):
    """Multi-layer pure-PyTorch B-spline KAN network."""

    def __init__(self, width=(3, 5, 1), grid_size: int = 5, spline_order: int = 3):
        super().__init__()
        self.width = list(width)
        layers = []
        for idx in range(len(self.width) - 1):
            gr = (0.0, 1.0) if idx == 0 else (-1.5, 1.5)
            layers.append(
                BSplineKANLayer(
                    in_dim=self.width[idx],
                    out_dim=self.width[idx + 1],
                    grid_size=grid_size,
                    spline_order=spline_order,
                    grid_range=gr,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
