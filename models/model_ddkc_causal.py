# -*- coding: utf-8 -*-
"""
Strictly causal and leakage-free DDKC with Coupled Dual-Stage Conceptual Memory
Forgetting Gate (CM-TFG) using a power-law decay kernel.

Key structural properties:
  1. Causal self-attention & inter-attention with explicit upper-triangular mask (diagonal=1),
     guaranteeing position t only attends to positions s <= t.
  2. Unidirectional LSTM with batch_first=True (prevents cross-student mixing across batch dim).
  3. Explicit response history (prev_resp) embedded into historical mastery states h_{t-1}.
  4. Pointwise B-spline KAN difficulty estimation (no cross-batch min/max normalization).
  5. CM-TFG Dual-Stage Forgetting Gate sharing concept decay parameters theta_c:
       - Stage 1 (Retrieval-Level Elapsed-Time Decay in CausalIA): adds exact elapsed-time
         power-law log-decay bias -lambda(c_t, c^{prev}_j) * ln(1 + max(t_t - t^{prev}_j, 0)).
       - Stage 2 (Readout-Level Power-Law Forgetting, Repetition Consolidation & Dual Prior Baseline):
         f_t = (1 + dt_skill_t)^{-lambda_eff_{t,c}} with first-exposure protection (n_{t,c}=0 => f_t=1)
         and decoupled baseline h_base_t = b_{c_t} + W_g h_bar_t (causal prefix mean).
  6. Non-bypass stable learning residual wired through y_tilde_t + Paper Eq. (4) readout.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.modular.kan_lite import BSplineKAN


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)


class CausalSA(nn.Module):
    """Causal multi-head self-attention block with residual LayerNorm and FFN."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = _causal_mask(x.size(1), x.device)
        attn_out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class CausalIA(nn.Module):
    """Causal multi-head cross-attention block (position t queries keys/values s <= t)."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = query.size(1)
        causal_mask = _causal_mask(seq_len, query.device)
        if attn_bias is None:
            attn_mask = causal_mask
        else:
            bsz = query.size(0)
            n_heads = self.attn.num_heads
            bias = attn_bias.to(query.dtype).masked_fill(causal_mask.unsqueeze(0), float("-inf"))
            attn_mask = (
                bias.unsqueeze(1)
                .expand(bsz, n_heads, seq_len, seq_len)
                .reshape(bsz * n_heads, seq_len, seq_len)
            )
        attn_out, _ = self.attn(query, key, value, attn_mask=attn_mask, need_weights=False)
        x = self.norm1(query + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class CoupledMemoryForgettingGate(nn.Module):
    """
    Coupled Dual-Stage Conceptual Memory Forgetting Gate (CM-TFG) with Power-Law Decay Kernel.

    Stage 1 (Retrieval-Level Elapsed-Time Decay in CausalIA):
        tau_{t,j} = ln(1 + max(t_t - t^{prev}_j, 0))
        lambda(c_t, c^{prev}_j) = lambda_{c_t}            if c^{prev}_j == c_t > 0
                                = alpha * lambda_{c_t}    otherwise
        attn_bias_{t,j} = -lambda(c_t, c^{prev}_j) * tau_{t,j}

    Stage 2 (Readout-Level Power-Law Forgetting, Repetition Consolidation & Dual Prior Baseline):
        lambda_c = softplus(theta_c) > 0,   beta_c = softplus(eta_c) > 0
        lambda_eff_{t,c} = lambda_{c_t} / (1 + beta_{c_t} * ln(1 + n_{t,c}))
        f_t = 1                                                    if n_{t,c} == 0 (first exposure)
            = (1 + dt_skill_t)^{-lambda_eff_{t,c}}                 if n_{t,c} > 0
        h_base_t = b_{c_t} + W_g h_bar_t
        y_tilde_t = f_t * y_t + (1 - f_t) * h_base_t
    """

    def __init__(
        self,
        num_skills: int,
        hidden_dim: int = 128,
        forgetting_init: float = -2.0,
        stability_init: float = -1.5,
        use_attn_decay: bool = True,
        use_state_decay: bool = True,
        param_scope: str = "concept",
        use_stability: bool = True,
        baseline_mode: str = "dual",
    ):
        super().__init__()
        if param_scope not in ("concept", "global"):
            raise ValueError(f"Unknown param_scope: {param_scope}")
        if baseline_mode not in ("dual", "zero"):
            raise ValueError(f"Unknown baseline_mode: {baseline_mode}")

        self.num_skills = num_skills
        self.hidden_dim = hidden_dim
        self.use_attn_decay = use_attn_decay
        self.use_state_decay = use_state_decay
        self.param_scope = param_scope
        self.use_stability = use_stability
        self.baseline_mode = baseline_mode

        # Concept-specific decay rate theta_c and stability rate eta_c (index 0 = padding)
        self.decay_rate = nn.Embedding(num_skills + 1, 1, padding_idx=0)
        nn.init.constant_(self.decay_rate.weight, forgetting_init)
        with torch.no_grad():
            self.decay_rate.weight[0].zero_()

        self.stability_rate = nn.Embedding(num_skills + 1, 1, padding_idx=0)
        nn.init.constant_(self.stability_rate.weight, stability_init)
        with torch.no_grad():
            self.stability_rate.weight[0].zero_()

        # Global shared parameters (used only when param_scope == "global")
        self.global_decay = nn.Parameter(torch.tensor([forgetting_init], dtype=torch.float32))
        self.global_stability = nn.Parameter(torch.tensor([stability_init], dtype=torch.float32))

        # Cross-concept retrieval decay multiplier alpha = softplus(cross_scale), initialized to 1.0
        init_cross = math.log(math.e - 1.0)
        self.cross_scale = nn.Parameter(torch.tensor([init_cross], dtype=torch.float32))

        # Decoupled dual baseline: concept prior embedding b_c + student long-term projection W_g h_bar
        self.concept_baseline = nn.Embedding(num_skills + 1, hidden_dim, padding_idx=0)
        nn.init.normal_(self.concept_baseline.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.concept_baseline.weight[0].zero_()
        self.global_baseline = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.student_base_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def _get_lambda(self, skill_ids: torch.Tensor) -> torch.Tensor:
        valid = (skill_ids > 0).unsqueeze(-1)
        if self.param_scope == "global":
            lam = F.softplus(self.global_decay).view(1, 1, 1).expand(skill_ids.size(0), skill_ids.size(1), 1)
        else:
            lam = F.softplus(self.decay_rate(skill_ids))
        return torch.where(valid, lam, torch.zeros_like(lam))

    def _get_beta(self, skill_ids: torch.Tensor) -> torch.Tensor:
        if not self.use_stability:
            return torch.zeros(
                skill_ids.size(0), skill_ids.size(1), 1,
                device=skill_ids.device, dtype=self.global_stability.dtype,
            )
        valid = (skill_ids > 0).unsqueeze(-1)
        if self.param_scope == "global":
            beta = F.softplus(self.global_stability).view(1, 1, 1).expand(skill_ids.size(0), skill_ids.size(1), 1)
        else:
            beta = F.softplus(self.stability_rate(skill_ids))
        return torch.where(valid, beta, torch.zeros_like(beta))

    def _get_concept_baseline(self, skill_ids: torch.Tensor) -> torch.Tensor:
        valid = (skill_ids > 0).unsqueeze(-1)
        if self.param_scope == "global":
            b_c = self.global_baseline.expand(skill_ids.size(0), skill_ids.size(1), self.hidden_dim)
        else:
            b_c = self.concept_baseline(skill_ids)
        return torch.where(valid, b_c, torch.zeros_like(b_c))

    def compute_attn_bias(
        self,
        skill: torch.Tensor,
        prev_skill: torch.Tensor,
        time_hr: torch.Tensor,
        prev_time_hr: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self.use_attn_decay:
            return None
        dt_mat = (time_hr.unsqueeze(2) - prev_time_hr.unsqueeze(1)).clamp(min=0.0)  # [B, L, L]
        tau_mat = torch.log1p(dt_mat)
        lam_q = self._get_lambda(skill)  # [B, L, 1]
        alpha = F.softplus(self.cross_scale)
        same_mask = (
            (skill.unsqueeze(2) == prev_skill.unsqueeze(1))
            & (skill.unsqueeze(2) > 0)
            & (prev_skill.unsqueeze(1) > 0)
        )
        rate_mat = torch.where(same_mask, lam_q, alpha * lam_q)
        return -rate_mat * tau_mat

    def forward(
        self,
        y_t: torch.Tensor,
        h_bar: torch.Tensor,
        skill: torch.Tensor,
        delta_t: torch.Tensor,
        rep_skill: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_state_decay:
            f_ones = torch.ones(y_t.size(0), y_t.size(1), 1, device=y_t.device, dtype=y_t.dtype)
            return y_t, f_ones

        lam = self._get_lambda(skill)
        beta = self._get_beta(skill)
        rep = torch.clamp(rep_skill, min=0.0).unsqueeze(-1)
        lam_eff = lam / (1.0 + beta * torch.log1p(rep))

        tau = torch.log1p(torch.clamp(delta_t, min=0.0)).unsqueeze(-1)
        f_raw = torch.exp(-lam_eff * tau)  # exact power-law kernel: (1 + delta_t)^{-lam_eff}

        if active_mask is None:
            active = (rep_skill > 0) & (skill > 0)
        else:
            active = active_mask & (skill > 0)
        f_t = torch.where(active.unsqueeze(-1), f_raw, torch.ones_like(f_raw))

        if self.baseline_mode == "zero":
            y_tilde = f_t * y_t
        else:
            b_c = self._get_concept_baseline(skill)
            h_base = b_c + self.student_base_proj(h_bar)
            y_tilde = f_t * y_t + (1.0 - f_t) * h_base

        return y_tilde, f_t

    @torch.no_grad()
    def get_parameter_stats(self) -> dict:
        if self.param_scope == "global":
            lam_g = float(F.softplus(self.global_decay).item())
            lam_stats = {"min": lam_g, "mean": lam_g, "std": 0.0, "median": lam_g, "max": lam_g}
            if self.use_stability:
                beta_g = float(F.softplus(self.global_stability).item())
                beta_stats = {"min": beta_g, "mean": beta_g, "std": 0.0, "median": beta_g, "max": beta_g}
            else:
                beta_stats = None
        else:
            lam = F.softplus(self.decay_rate.weight[1:]).detach().cpu().numpy().flatten()
            lam_stats = {
                "min": float(lam.min()),
                "mean": float(lam.mean()),
                "std": float(lam.std()),
                "median": float(torch.median(torch.from_numpy(lam)).item()),
                "max": float(lam.max()),
            }
            if self.use_stability:
                beta = F.softplus(self.stability_rate.weight[1:]).detach().cpu().numpy().flatten()
                beta_stats = {
                    "min": float(beta.min()),
                    "mean": float(beta.mean()),
                    "std": float(beta.std()),
                    "median": float(torch.median(torch.from_numpy(beta)).item()),
                    "max": float(beta.max()),
                }
            else:
                beta_stats = None
        cross_alpha = float(F.softplus(self.cross_scale).item()) if self.use_attn_decay else None
        return {"lambda_stats": lam_stats, "beta_stats": beta_stats, "cross_alpha": cross_alpha}


class CausalDDKC(nn.Module):
    """Strictly causal DDKC with optional Coupled Dual-Stage Conceptual Memory Forgetting Gate (CM-TFG)."""

    def __init__(
        self,
        num_items: int,
        num_skills: int,
        embed_size: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 8,
        drop_prob: float = 0.2,
        use_forgetting: bool = True,
        forgetting_init: float = -2.0,
        stability_init: float = -1.5,
        use_attn_decay: bool = True,
        use_state_decay: bool = True,
        param_scope: str = "concept",
        use_stability: bool = True,
        baseline_mode: str = "dual",
        interval_mode: str = "skill",
    ):
        super().__init__()
        if interval_mode not in ("eff", "skill", "prev"):
            raise ValueError(f"Unknown interval_mode: {interval_mode}")
        self.use_forgetting = use_forgetting
        self.interval_mode = interval_mode
        self.hidden_dim = hidden_dim

        # Embeddings (index 0 reserved for padding / no-history)
        emb_half = embed_size // 2
        self.item_embeds = nn.Embedding(num_items + 1, emb_half, padding_idx=0)
        self.skill_embeds = nn.Embedding(num_skills + 1, emb_half, padding_idx=0)
        self.resp_embeds = nn.Embedding(3, hidden_dim, padding_idx=0)  # 0=none, 1=wrong, 2=correct

        # Pointwise KAN difficulty estimator
        self.kan = BSplineKAN(width=(3, 5, 1), grid_size=5, spline_order=3)
        self.diff_proj = nn.Linear(1, hidden_dim)
        self.prev_diff_proj = nn.Linear(1, hidden_dim)

        # Query encoder (current question + skill + difficulty, causal self-attention)
        self.query_in = nn.Linear(2 * emb_half, hidden_dim)
        self.sa_query = CausalSA(hidden_dim, num_heads, drop_prob)

        # Historical interaction cell encoder (past item, past skill, past response, past difficulty)
        self.hist_in = nn.Linear(2 * emb_half + hidden_dim, hidden_dim)
        self.sa_hist = CausalSA(hidden_dim, num_heads, drop_prob)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=False)

        # Coupled dual-stage forgetting gate & causal knowledge perception
        self.forget_gate = CoupledMemoryForgettingGate(
            num_skills=num_skills,
            hidden_dim=hidden_dim,
            forgetting_init=forgetting_init,
            stability_init=stability_init,
            use_attn_decay=use_attn_decay,
            use_state_decay=use_state_decay,
            param_scope=param_scope,
            use_stability=use_stability,
            baseline_mode=baseline_mode,
        )
        self.ia_kt = CausalIA(hidden_dim, num_heads, drop_prob)

        # Stable learning residual & difficulty-modulated output head
        self.dropout = nn.Dropout(drop_prob)
        self.lin_sl = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.lin_out = nn.Linear(2 * hidden_dim, 1)
        self.diff_scale = nn.Parameter(torch.tensor(0.0))

    def _compute_diff(self, feat: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = feat.shape
        raw = self.kan(feat.reshape(-1, 3)).reshape(bsz, seq_len, 1)
        d_dyn = torch.sigmoid(raw)
        return d_dyn * valid_mask.unsqueeze(-1).to(d_dyn.dtype)

    def _select_delta_t_and_mask(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.interval_mode == "skill":
            return batch["dt_skill"], batch["rep_skill"] > 0
        if self.interval_mode == "prev":
            return batch["dt_prev"], batch["prev_resp"] > 0
        return (
            torch.where(batch["dt_skill"] > 0, batch["dt_skill"], batch["dt_prev"]),
            batch["prev_resp"] > 0,
        )

    def forward(self, batch: dict, pre_weight: Optional[torch.Tensor] = None) -> dict:
        item = batch["item"]
        skill = batch["skill"]
        prev_item = batch["prev_item"]
        prev_skill = batch["prev_skill"]
        prev_resp = batch["prev_resp"]
        d_feat = batch["d"]
        prev_d_feat = batch["prev_d"]

        # 1. Pointwise dynamic difficulty
        d_dyn = self._compute_diff(d_feat, item > 0)
        prev_d_dyn = self._compute_diff(prev_d_feat, prev_resp > 0)

        # 2. Current query representation e_t
        q_emb = torch.cat([self.item_embeds(item), self.skill_embeds(skill)], dim=-1)
        e_in = self.query_in(q_emb) + self.diff_proj(d_dyn)
        e_in = e_in * (item > 0).unsqueeze(-1).to(e_in.dtype)
        e_t = self.sa_query(e_in)

        # 3. Historical interaction sequence -> unidirectional mastery state h_{t-1}
        p_emb = torch.cat(
            [self.item_embeds(prev_item), self.skill_embeds(prev_skill), self.resp_embeds(prev_resp)],
            dim=-1,
        )
        h_in = self.hist_in(p_emb) + self.prev_diff_proj(prev_d_dyn)
        h_in = h_in * (prev_resp > 0).unsqueeze(-1).to(h_in.dtype)
        h_in = self.sa_hist(h_in)
        h_prev, _ = self.lstm(h_in)

        # Causal prefix mean h_bar_t (student long-term general mastery baseline)
        valid_hist = (prev_resp > 0).unsqueeze(-1).to(h_prev.dtype)
        h_bar = torch.cumsum(h_prev * valid_hist, dim=1) / torch.cumsum(valid_hist, dim=1).clamp(min=1.0)

        # 4. Stage 1: Exact elapsed-time retrieval decay inside CausalIA
        if self.use_forgetting:
            attn_bias = self.forget_gate.compute_attn_bias(
                skill=skill,
                prev_skill=prev_skill,
                time_hr=batch["time_hr"],
                prev_time_hr=batch["prev_time_hr"],
            )
        else:
            attn_bias = None
        y_t = self.ia_kt(query=e_t, key=h_prev, value=h_prev, attn_bias=attn_bias)

        # 5. Stage 2: Readout-level power-law forgetting, repetition consolidation & dual baseline
        if self.use_forgetting:
            delta_t, active_mask = self._select_delta_t_and_mask(batch)
            y_tilde, f_t = self.forget_gate(
                y_t=y_t,
                h_bar=h_bar,
                skill=skill,
                delta_t=delta_t,
                rep_skill=batch["rep_skill"],
                active_mask=active_mask,
            )
        else:
            y_tilde = y_t
            f_t = torch.ones(y_t.size(0), y_t.size(1), 1, device=y_t.device, dtype=y_t.dtype)

        # 6. Stable learning residual (uses y_tilde directly, no Stage 2 bypass) + Eq. (4) readout
        if pre_weight is not None:
            h_res = y_tilde * pre_weight.view(-1, 1, 1)
        else:
            h_res = y_tilde
        mastery = self.ffn(y_tilde + self.dropout(F.relu(self.lin_sl(h_res))))
        logits = self.lin_out(torch.cat([mastery, e_t], dim=-1)).squeeze(-1)
        logits = logits - F.softplus(self.diff_scale) * d_dyn.squeeze(-1)

        return {"logits": logits, "cell_feat": y_tilde, "d_dyn": d_dyn, "retention": f_t}
