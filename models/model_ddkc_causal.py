# -*- coding: utf-8 -*-
"""
Strictly causal and leakage-free DDKC-TFG architecture.

Key structural fixes over original models/model_ddkc.py:
  1. Causal self-attention & inter-attention with explicit upper-triangular mask (diagonal=1),
     guaranteeing position t only attends to positions s <= t.
  2. Unidirectional LSTM with batch_first=True (prevents cross-student mixing across batch dim).
  3. Explicit response history (prev_resp) embedded into historical mastery states h_{t-1}.
  4. Pointwise B-spline KAN difficulty estimation (no cross-batch min/max normalization).
  5. Concept-adaptive Time Forgetting Gate aligned with elapsed time dt_t from step t-1 to t
     (or same-concept elapsed time), with learnable baseline interpolation h_base = W_b h + b_b.
  6. Difficulty-modulated readout matching Paper Eq. (4).
"""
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

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        mask = _causal_mask(query.size(1), query.device)
        attn_out, _ = self.attn(query, key, value, attn_mask=mask, need_weights=False)
        x = self.norm1(query + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class CausalTimeForgettingGate(nn.Module):
    """
    Concept-adaptive exponential forgetting gate with learnable baseline state:
        tau_t = ln(1 + max(delta_t, 0))
        lambda_c = softplus(theta_c) > 0
        f_t = exp(-lambda_c * tau_t)
        h_tilde = f_t * h_prev + (1 - f_t) * (W_b h_prev + b_b)
    """

    def __init__(self, num_skills: int, hidden_dim: int = 128, init_val: float = -2.0, mode: str = "adaptive"):
        super().__init__()
        if mode not in ("adaptive", "global", "zero_base"):
            raise ValueError(f"Unknown forgetting mode: {mode}")
        self.mode = mode
        self.decay_rate = nn.Embedding(num_skills + 1, 1, padding_idx=0)
        nn.init.constant_(self.decay_rate.weight, init_val)
        with torch.no_grad():
            self.decay_rate.weight[0].zero_()
        self.global_decay = nn.Parameter(torch.tensor([init_val], dtype=torch.float32))
        self.forget_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, h_prev: torch.Tensor, skill_ids: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        tau = torch.log1p(torch.clamp(delta_t, min=0.0)).unsqueeze(-1)  # [B, L, 1]
        if self.mode == "global":
            lam = F.softplus(self.global_decay).view(1, 1, 1).expand_as(tau)
        else:
            lam = F.softplus(self.decay_rate(skill_ids))  # [B, L, 1]
        lam = torch.where(skill_ids.unsqueeze(-1) > 0, lam, torch.zeros_like(lam))

        f = torch.exp(-lam * tau)  # [B, L, 1], equals 1.0 exactly where delta_t == 0
        if self.mode == "zero_base":
            return f * h_prev
        h_base = self.forget_proj(h_prev)
        return f * h_prev + (1.0 - f) * h_base


class CausalDDKC(nn.Module):
    """Strictly causal DDKC with optional Adaptive Time Forgetting Gate."""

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
        forgetting_mode: str = "adaptive",
        interval_mode: str = "eff",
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

        # Time forgetting gate & causal knowledge perception
        self.forget_gate = CausalTimeForgettingGate(
            num_skills=num_skills,
            hidden_dim=hidden_dim,
            init_val=forgetting_init,
            mode=forgetting_mode,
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

    def _select_delta_t(self, batch: dict) -> torch.Tensor:
        if self.interval_mode == "skill":
            return batch["dt_skill"]
        if self.interval_mode == "prev":
            return batch["dt_prev"]
        return torch.where(batch["dt_skill"] > 0, batch["dt_skill"], batch["dt_prev"])

    def forward(self, batch: dict, pre_weight: torch.Tensor = None) -> dict:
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

        # 4. Adaptive Time Forgetting Gate (aligned with elapsed time up to current step t)
        if self.use_forgetting:
            delta_t = self._select_delta_t(batch)
            h_tilde = self.forget_gate(h_prev, skill, delta_t)
        else:
            h_tilde = h_prev

        # 5. Causal knowledge perception + stable learning residual + Eq. (4) readout
        y_t = self.ia_kt(query=e_t, key=h_tilde, value=h_tilde)
        if pre_weight is not None:
            h_res = h_tilde * pre_weight.view(-1, 1, 1)
        else:
            h_res = h_tilde
        mastery = self.ffn(y_t + self.dropout(F.relu(self.lin_sl(h_res))))
        logits = self.lin_out(torch.cat([mastery, e_t], dim=-1)).squeeze(-1)
        logits = logits - F.softplus(self.diff_scale) * d_dyn.squeeze(-1)

        return {"logits": logits, "cell_feat": h_tilde, "d_dyn": d_dyn}
