# -*- coding: utf-8 -*-
"""
Device-agnostic Random Fourier Features (RFF) sample reweighting for Stable Learning.
Eliminates hardcoded .cuda() calls and prevents NaN division in RFF normalization.
"""
import math
import torch


def _random_fourier_features(x: torch.Tensor, w_freq: torch.Tensor, b_bias: torch.Tensor, num_f: int) -> torch.Tensor:
    """Map [N, R, 1] features to [N, R, num_f] normalized RFF space."""
    mid = torch.matmul(x, w_freq.t()) + b_bias  # [N, R, num_f]
    mid = mid - mid.min(dim=1, keepdim=True)[0]
    denom = mid.max(dim=1, keepdim=True)[0].clamp(min=1e-6)
    mid = (mid / denom) * (math.pi / 2.0)
    scale = math.sqrt(2.0 / max(num_f, 1))
    return scale * (torch.cos(mid) + torch.sin(mid))


def _weighted_cov(feat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute weighted covariance matrix [R, R] for feat [N, R] and normalized weights [N, 1]."""
    w = weight.view(-1, 1)
    wx = w * feat
    cov = torch.matmul(wx.t(), feat)
    mean = wx.sum(dim=0, keepdim=True)
    return cov - torch.matmul(mean.t(), mean)


def _rff_decorrelation_loss(rff_feats: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Sum of squared off-diagonal entries of weighted covariance across RFF spaces."""
    loss = rff_feats.new_zeros(())
    for i in range(rff_feats.size(-1)):
        cov = _weighted_cov(rff_feats[:, :, i], weight)
        cov_sq = cov * cov
        loss = loss + cov_sq.sum() - torch.diagonal(cov_sq).sum()
    return loss


def learn_sample_weights(
    c_feat: torch.Tensor,
    pre_features: torch.Tensor,
    pre_weights: torch.Tensor,
    steps: int = 10,
    lr: float = 1.0,
    num_f: int = 1,
    lambdap: float = 70.0,
    decay_pow: float = 2.0,
    presave_ratio: float = 0.9,
    global_epoch: int = 0,
    step_idx: int = 0,
):
    """
    Optimize per-sample weights w in [B, 1] so that RFF-transformed features become decorrelated.

    Returns:
        w_norm: detached normalized weights [B, 1] summing to B
        new_pre_features: updated EMA feature bank [B_bank, D]
        new_pre_weights: updated EMA weight bank [B_bank, 1]
    """
    if c_feat.dim() == 3:
        c_feat = c_feat.squeeze(-1)
    bsz, feat_dim = c_feat.shape
    device = c_feat.device

    if bsz < 2 or pre_features.size(0) != bsz:
        return torch.ones(bsz, 1, device=device), pre_features.detach(), pre_weights.detach()

    c_det = c_feat.detach()
    pre_f = pre_features.detach()
    pre_w = pre_weights.detach()

    all_feat = torch.cat([c_det, pre_f], dim=0).unsqueeze(-1)  # [2B, D, 1]
    w_freq = torch.randn(num_f, 1, device=device, dtype=c_det.dtype)
    b_bias = (2.0 * math.pi) * torch.rand(1, feat_dim, num_f, device=device, dtype=c_det.dtype)
    rff_all = _random_fourier_features(all_feat, w_freq, b_bias, num_f).detach()

    lambdap_eff = lambdap * max(0.01, 1.0 ** (global_epoch // 5))

    with torch.enable_grad():
        w = torch.ones(bsz, 1, device=device, dtype=c_det.dtype, requires_grad=True)
        opt = torch.optim.SGD([w], lr=lr, momentum=0.9)
        for s in range(steps):
            if s == steps // 2:
                for pg in opt.param_groups:
                    pg["lr"] = lr * 0.1
            opt.zero_grad()
            all_w = torch.softmax(torch.cat([w, pre_w], dim=0), dim=0)
            loss_cov = _rff_decorrelation_loss(rff_all, all_w)
            loss_reg = torch.softmax(w, dim=0).pow(decay_pow).sum()
            loss = loss_cov / lambdap_eff + loss_reg
            loss.backward()
            opt.step()

    w_det = w.detach()
    if global_epoch == 0 and step_idx < 10:
        new_pre_w = (pre_w * step_idx + w_det) / (step_idx + 1)
    else:
        new_pre_w = pre_w * presave_ratio + w_det * (1.0 - presave_ratio)
    new_pre_f = pre_f * presave_ratio + c_det * (1.0 - presave_ratio)

    w_norm = torch.softmax(w_det, dim=0) * float(bsz)
    return w_norm, new_pre_f.detach(), new_pre_w.detach()
