# -*- coding: utf-8 -*-
"""
Unified strictly-causal baseline runner (DKT, DKT-Forgetting, DKVMN, SAKT, AKT, FoLiBiKT)
aligned 1:1 with data/data_process_causal.py and run_causal.py:
  - Identical user-level train/val split (zero student overlap between train, val, and test)
  - Identical per-user chronological mergesort + float64 timestamp differencing
  - Identical stratified evaluation metrics (AUC, ACC, MAE, RMSE, ECE, Brier,
    first_exposure, skill_le1h, skill_1h_24h, skill_gt24h, le24h, gt24h)
  - Multi-seed support with progressive CSV persistence and mean/std summary
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from data.data_process_causal import build_sequences, make_batches
from run_causal import _stratum_metrics, compute_ece, resolve_device

DATASET_DEFAULTS = {
    "assistments17": {"batch_size": 64, "num_epochs": 30},
    "algebra05": {"batch_size": 64, "num_epochs": 25},
    "nips34": {"batch_size": 32, "num_epochs": 40},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_baseline_dataset(
    dataset: str,
    max_length: int = 200,
    val_ratio: float = 0.2,
    seed: int = 0,
    max_users: int = None,
):
    """
    Load train/val/test sequences using the exact same user-level split, chronological sorting,
    and float64 timestamp feature pipeline as data_process_causal.load_dataset().
    """
    data_dir = os.path.join("data", dataset)
    train_full = pd.read_csv(os.path.join(data_dir, "preprocessed_data_train.csv"), sep="\t")
    test_df = pd.read_csv(os.path.join(data_dir, "preprocessed_data_test.csv"), sep="\t")
    full_df = pd.read_csv(
        os.path.join(data_dir, "preprocessed_data.csv"),
        sep="\t",
        usecols=["item_id", "skill_id"],
    )
    num_items = int(full_df["item_id"].max() + 1)
    num_skills = int(full_df["skill_id"].max() + 1)

    rng = np.random.RandomState(seed)
    users = train_full["user_id"].unique()
    rng.shuffle(users)
    if max_users is not None:
        users = users[:max_users]
        test_users = test_df["user_id"].unique()[: max(1, int(max_users * 0.25))]
        test_df = test_df[test_df["user_id"].isin(test_users)]
    n_val = int(len(users) * val_ratio)
    val_df = train_full[train_full["user_id"].isin(users[:n_val])]
    train_df = train_full[train_full["user_id"].isin(users[n_val:])]

    # Baselines do not consume KAN difficulty features; pass zero placeholders to reuse exact causal chunking
    tr_seqs = build_sequences(train_df, np.zeros((len(train_df), 3), dtype=np.float32), max_length)
    va_seqs = build_sequences(val_df, np.zeros((len(val_df), 3), dtype=np.float32), max_length)
    te_seqs = build_sequences(test_df, np.zeros((len(test_df), 3), dtype=np.float32), max_length)

    meta = {
        "num_items": num_items,
        "num_skills": num_skills,
        "n_train_users": int(train_df["user_id"].nunique()),
        "n_val_users": int(val_df["user_id"].nunique()),
        "n_test_users": int(test_df["user_id"].nunique()),
        "n_train_rows": len(train_df),
        "n_val_rows": len(val_df),
        "n_test_rows": len(test_df),
    }
    return {"train": tr_seqs, "val": va_seqs, "test": te_seqs}, meta


class DKT(nn.Module):
    def __init__(self, num_skills, embed_dim=128, drop=0.2):
        super().__init__()
        self.num_skills = num_skills
        self.inter_emb = nn.Embedding(2 * num_skills + 2, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, embed_dim, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(embed_dim, num_skills + 1)

    def forward(self, ps, pi, pl, cs, ci, dt=None, dt_skill=None, rep_cnt=None):
        inter_id = torch.where(ps > 0, ps + pl * self.num_skills, torch.zeros_like(ps))
        h, _ = self.lstm(self.inter_emb(inter_id))
        logits = self.out(self.drop(h))
        return torch.gather(logits, 2, cs.unsqueeze(-1)).squeeze(-1)


class DKTForgetting(nn.Module):
    """Nagatani et al. (WWW 2019): DKT + elapsed time, same-skill time, repeat count."""

    def __init__(self, num_skills, embed_dim=128, time_dim=16, drop=0.2):
        super().__init__()
        self.num_skills = num_skills
        self.inter_emb = nn.Embedding(2 * num_skills + 2, embed_dim, padding_idx=0)
        self.time_proj = nn.Sequential(nn.Linear(3, time_dim), nn.ReLU())
        self.lstm = nn.LSTM(embed_dim + time_dim, embed_dim, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(embed_dim + time_dim, num_skills + 1)

    def forward(self, ps, pi, pl, cs, ci, dt=None, dt_skill=None, rep_cnt=None):
        inter_id = torch.where(ps > 0, ps + pl * self.num_skills, torch.zeros_like(ps))
        t_feat = torch.stack(
            [
                torch.log1p(torch.clamp(dt, min=0.0)),
                torch.log1p(torch.clamp(dt_skill, min=0.0)),
                torch.log1p(torch.clamp(rep_cnt, min=0.0)),
            ],
            dim=-1,
        )
        t_emb = self.time_proj(t_feat)
        h, _ = self.lstm(torch.cat([self.inter_emb(inter_id), t_emb], dim=-1))
        logits = self.out(self.drop(torch.cat([h, t_emb], dim=-1)))
        return torch.gather(logits, 2, cs.unsqueeze(-1)).squeeze(-1)


class DKVMN(nn.Module):
    def __init__(self, num_skills, dim=128, mem_size=20, drop=0.2):
        super().__init__()
        self.num_skills = num_skills
        self.mem_size = mem_size
        self.k_emb = nn.Embedding(num_skills + 1, dim, padding_idx=0)
        self.v_emb = nn.Embedding(2 * num_skills + 2, dim, padding_idx=0)
        self.Mk = nn.Parameter(torch.randn(mem_size, dim) * 0.1)
        self.Mv0 = nn.Parameter(torch.randn(1, mem_size, dim) * 0.1)
        self.f_fc = nn.Linear(2 * dim, dim)
        self.p_fc = nn.Linear(dim, 1)
        self.erase = nn.Linear(dim, dim)
        self.add = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, ps, pi, pl, cs, ci, dt=None, dt_skill=None, rep_cnt=None):
        B, L = cs.shape
        Mv = self.Mv0.expand(B, -1, -1).clone()
        k = self.k_emb(cs)
        preds = []
        for t in range(L):
            if t > 0:
                ps_t = ps[:, t]
                pl_t = pl[:, t]
                valid = (ps_t > 0).unsqueeze(-1).unsqueeze(-1).float()
                uid = torch.where(ps_t > 0, ps_t + pl_t * self.num_skills, torch.zeros_like(ps_t))
                k_prev = self.k_emb(ps_t)
                w_prev = F.softmax(torch.matmul(k_prev, self.Mk.t()), dim=-1).unsqueeze(-1)
                v_t = self.v_emb(uid)
                e_t = torch.sigmoid(self.erase(v_t)).unsqueeze(1)
                a_t = torch.tanh(self.add(v_t)).unsqueeze(1)
                Mv_next = Mv * (1.0 - w_prev * e_t) + w_prev * a_t
                Mv = valid * Mv_next + (1.0 - valid) * Mv

            k_t = k[:, t, :]
            w_t = F.softmax(torch.matmul(k_t, self.Mk.t()), dim=-1).unsqueeze(1)
            r_t = torch.bmm(w_t, Mv).squeeze(1)
            f_t = torch.tanh(self.f_fc(torch.cat([r_t, k_t], dim=-1)))
            preds.append(self.p_fc(self.drop(f_t)).squeeze(-1))
        return torch.stack(preds, dim=1)


class SAKT(nn.Module):
    def __init__(self, num_skills, max_len=200, dim=128, n_heads=8, drop=0.2):
        super().__init__()
        self.num_skills = num_skills
        self.s_emb = nn.Embedding(num_skills + 1, dim, padding_idx=0)
        self.inter_emb = nn.Embedding(2 * num_skills + 2, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len + 1, dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=drop, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(dim, 1)

    def forward(self, ps, pi, pl, cs, ci, dt=None, dt_skill=None, rep_cnt=None):
        B, L = cs.shape
        pos = torch.arange(L, device=cs.device).unsqueeze(0).expand(B, -1)
        inter_id = torch.where(ps > 0, ps + pl * self.num_skills, torch.zeros_like(ps))
        q = self.drop(self.s_emb(cs) + self.pos_emb(pos))
        kv = self.drop(self.inter_emb(inter_id) + self.pos_emb(pos))
        causal_mask = torch.triu(torch.ones(L, L, device=cs.device, dtype=torch.bool), diagonal=1)
        attn_out, _ = self.attn(q, kv, kv, attn_mask=causal_mask, need_weights=False)
        x = self.norm1(q + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return self.out(x).squeeze(-1)


class AKT(nn.Module):
    def __init__(self, num_items, num_skills, dim=128, n_heads=8, drop=0.2):
        super().__init__()
        self.num_skills = num_skills
        self.s_emb = nn.Embedding(num_skills + 1, dim, padding_idx=0)
        self.s_diff = nn.Embedding(num_skills + 1, dim, padding_idx=0)
        self.i_diff = nn.Embedding(num_items + 1, 1, padding_idx=0)
        self.inter_emb = nn.Embedding(2 * num_skills + 2, dim, padding_idx=0)
        self.inter_diff = nn.Embedding(2 * num_skills + 2, dim, padding_idx=0)

        self.n_heads = n_heads
        self.d_k = dim // n_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.gamma = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.out = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(dim, 1))

    def forward(self, ps, pi, pl, cs, ci, dt=None, dt_skill=None, rep_cnt=None):
        B, L = cs.shape
        q_raw = self.s_emb(cs) + self.i_diff(ci) * self.s_diff(cs)
        inter_id = torch.where(ps > 0, ps + pl * self.num_skills, torch.zeros_like(ps))
        x_raw = self.inter_emb(inter_id) + self.i_diff(pi) * self.inter_diff(inter_id)

        Q = self.q_proj(q_raw).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(self.s_emb(ps) + self.i_diff(pi) * self.s_diff(ps)).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(x_raw).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        idx = torch.arange(L, device=cs.device)
        dist = torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0)).float().unsqueeze(0).unsqueeze(0)
        scores = scores - F.softplus(self.gamma) * dist
        causal_mask = torch.triu(torch.ones(L, L, device=cs.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
        attn = self.drop(F.softmax(scores, dim=-1))
        h = self.o_proj(torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, L, -1))
        h = self.norm1(q_raw + self.drop(h))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return self.out(torch.cat([h, q_raw], dim=-1)).squeeze(-1)


class FoLiBiKT(nn.Module):
    """Im et al. (CIKM 2023): AKT + Forgetting-aware Linear Bias on attention."""

    def __init__(self, num_items, num_skills, dim=128, n_heads=8, drop=0.2):
        super().__init__()
        self.num_skills = num_skills
        self.s_emb = nn.Embedding(num_skills + 1, dim, padding_idx=0)
        self.s_diff = nn.Embedding(num_skills + 1, dim, padding_idx=0)
        self.i_diff = nn.Embedding(num_items + 1, 1, padding_idx=0)
        self.inter_emb = nn.Embedding(2 * num_skills + 2, dim, padding_idx=0)
        self.inter_diff = nn.Embedding(2 * num_skills + 2, dim, padding_idx=0)

        self.n_heads = n_heads
        self.d_k = dim // n_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        slopes = torch.tensor([2.0 ** (-8.0 * (i + 1) / n_heads) for i in range(n_heads)]).view(1, n_heads, 1, 1)
        self.folibi_beta = nn.Parameter(slopes)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.out = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(dim, 1))

    def forward(self, ps, pi, pl, cs, ci, dt=None, dt_skill=None, rep_cnt=None):
        B, L = cs.shape
        q_raw = self.s_emb(cs) + self.i_diff(ci) * self.s_diff(cs)
        inter_id = torch.where(ps > 0, ps + pl * self.num_skills, torch.zeros_like(ps))
        x_raw = self.inter_emb(inter_id) + self.i_diff(pi) * self.inter_diff(inter_id)

        Q = self.q_proj(q_raw).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(self.s_emb(ps) + self.i_diff(pi) * self.s_diff(ps)).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(x_raw).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        idx = torch.arange(L, device=cs.device)
        dist = torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0)).float().unsqueeze(0).unsqueeze(0)
        if dt is not None:
            cum_t = torch.cumsum(torch.log1p(torch.clamp(dt, min=0.0)), dim=1)
            time_dist = torch.abs(cum_t.unsqueeze(2) - cum_t.unsqueeze(1)).unsqueeze(1)
            bias_dist = 0.5 * dist + 0.5 * time_dist
        else:
            bias_dist = dist
        scores = scores - F.softplus(self.folibi_beta) * bias_dist
        causal_mask = torch.triu(torch.ones(L, L, device=cs.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
        attn = self.drop(F.softmax(scores, dim=-1))
        h = self.o_proj(torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, L, -1))
        h = self.norm1(q_raw + self.drop(h))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return self.out(torch.cat([h, q_raw], dim=-1)).squeeze(-1)


def build_model(name, num_items, num_skills, max_length):
    if name == "dkt":
        return DKT(num_skills)
    if name == "dkt_f":
        return DKTForgetting(num_skills)
    if name == "dkvmn":
        return DKVMN(num_skills)
    if name == "sakt":
        return SAKT(num_skills, max_len=max_length)
    if name == "akt":
        return AKT(num_items, num_skills)
    if name == "folibikt":
        return FoLiBiKT(num_items, num_skills)
    raise ValueError(f"Unknown model: {name}")


def forward_baseline_batch(model: nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    ps = batch["prev_skill"].to(device)
    pi = batch["prev_item"].to(device)
    pl = (batch["prev_resp"] == 2).long().to(device)
    cs = batch["skill"].to(device)
    ci = batch["item"].to(device)
    dt = batch["dt_prev"].to(device)
    dt_skill = batch["dt_skill"].to(device)
    rep_cnt = batch["rep_skill"].to(device)
    return model(ps, pi, pl, cs, ci, dt=dt, dt_skill=dt_skill, rep_cnt=rep_cnt)


@torch.no_grad()
def evaluate_baseline(model: nn.Module, batches: list, device: torch.device) -> dict:
    model.eval()
    preds, trues, dt_prevs, dt_skills, rep_skills = [], [], [], [], []
    for batch in batches:
        logits = forward_baseline_batch(model, batch, device)
        labels = batch["label"]
        mask = labels >= 0
        preds.append(torch.sigmoid(logits[mask.to(device)]).cpu().numpy())
        trues.append(labels[mask].numpy())
        dt_prevs.append(batch["dt_prev"][mask].numpy())
        dt_skills.append(batch["dt_skill"][mask].numpy())
        rep_skills.append(batch["rep_skill"][mask].numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    dt_p = np.concatenate(dt_prevs)
    dt_s = np.concatenate(dt_skills)
    rep_s = np.concatenate(rep_skills)

    return {
        "n": int(len(y_true)),
        "AUC": float(roc_auc_score(y_true, y_pred)),
        "ACC": float(accuracy_score(y_true, y_pred.round())),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "ECE": float(compute_ece(y_true, y_pred)),
        "Brier": float(brier_score_loss(y_true, y_pred)),
        "first_exposure": _stratum_metrics(y_true, y_pred, rep_s == 0),
        "skill_le1h": _stratum_metrics(y_true, y_pred, (rep_s > 0) & (dt_s <= 1.0)),
        "skill_1h_24h": _stratum_metrics(y_true, y_pred, (rep_s > 0) & (dt_s > 1.0) & (dt_s <= 24.0)),
        "skill_gt24h": _stratum_metrics(y_true, y_pred, (rep_s > 0) & (dt_s > 24.0)),
        "le24h": _stratum_metrics(y_true, y_pred, dt_p <= 24.0),
        "gt24h": _stratum_metrics(y_true, y_pred, dt_p > 24.0),
    }


def _round_or_nan(val, ndigits=5):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    return round(float(val), ndigits)


def build_parser():
    parser = argparse.ArgumentParser(description="Strictly-Causal Baseline Runner (aligned with CM-TFG)")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--models", type=str, default="dkt,dkt_f,dkvmn,sakt,akt,folibikt")
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=200)
    parser.add_argument("--max_users", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds (overrides --seed)")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out_dir", type=str, default="runs_causal/baselines")
    parser.add_argument("--skip_existing", action="store_true", help="Resume by loading existing per-run JSON instead of retraining")
    return parser


def main():
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    dcfg = DATASET_DEFAULTS.get(args.dataset, {"batch_size": 64, "num_epochs": 30})
    num_epochs = args.num_epochs or dcfg["num_epochs"]
    batch_size = args.batch_size or dcfg["batch_size"]

    model_names = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    seed_str = args.seeds if args.seeds is not None else str(args.seed)
    seeds = [int(s.strip()) for s in seed_str.split(",") if s.strip()]

    os.makedirs(args.out_dir, exist_ok=True)
    json_dir = os.path.join(args.out_dir, "json")
    os.makedirs(json_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f"baseline_results_{args.dataset}.csv")

    rows = []
    for seed in seeds:
        data, meta = load_baseline_dataset(
            dataset=args.dataset,
            max_length=args.max_length,
            val_ratio=0.2,
            seed=seed,
            max_users=args.max_users,
        )
        val_batches = make_batches(data["val"], batch_size, shuffle=False)
        test_batches = make_batches(data["test"], batch_size, shuffle=False)

        for m_name in model_names:
            detail_path = os.path.join(json_dir, f"{args.dataset}_{m_name}_s{seed}.json")
            if args.skip_existing and os.path.isfile(detail_path):
                with open(detail_path, "r", encoding="utf-8") as f:
                    detail = json.load(f)
                test_res = detail["test"]
                best_epoch = detail["best_epoch"]
                best_val_auc = detail["best_val_auc"]
                n_params_m = detail["params_m"]
                sec_per_epoch = detail["sec_per_epoch"]
                elapsed = detail["elapsed_sec"]
                print(
                    f"[RESUME] Skipping existing {args.dataset} | {m_name.upper()} | s={seed} "
                    f"(AUC={test_res['AUC']:.5f})",
                    flush=True,
                )
            else:
                set_seed(seed)
                rng = np.random.RandomState(seed)
                model = build_model(m_name, meta["num_items"], meta["num_skills"], args.max_length).to(device)
                n_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
                opt = torch.optim.Adam(model.parameters(), lr=args.lr)
                bce = nn.BCEWithLogitsLoss()

                best_val_auc, best_epoch, best_state, wait = -1.0, 0, None, 0
                t_start = time.time()
                epochs_run = 0
                for epoch in range(1, num_epochs + 1):
                    epochs_run = epoch
                    model.train()
                    train_batches = make_batches(data["train"], batch_size, shuffle=True, rng=rng)
                    for batch in train_batches:
                        opt.zero_grad()
                        logits = forward_baseline_batch(model, batch, device)
                        labels = batch["label"].to(device)
                        mask = labels >= 0
                        loss = bce(logits[mask], labels[mask].float())
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                        opt.step()

                    val_res = evaluate_baseline(model, val_batches, device)
                    is_best = val_res["AUC"] > best_val_auc
                    if is_best:
                        best_val_auc = val_res["AUC"]
                        best_epoch = epoch
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                    print(
                        f"[{args.dataset} | {m_name.upper()} | s={seed}] "
                        f"Ep {epoch:02d}/{num_epochs:02d} Val AUC={val_res['AUC']:.4f} ACC={val_res['ACC']:.4f}"
                        f"{' *' if is_best else ''}",
                        flush=True,
                    )
                    if wait >= args.patience:
                        print(f"Early stopping {m_name.upper()} at epoch {epoch} (best={best_epoch}).", flush=True)
                        break

                elapsed = time.time() - t_start
                sec_per_epoch = elapsed / max(1, epochs_run)

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                test_res = evaluate_baseline(model, test_batches, device)
                print(
                    f"==> {m_name.upper()} Test ({args.dataset}, s={seed}): "
                    f"AUC={test_res['AUC']:.5f} ACC={test_res['ACC']:.5f} RMSE={test_res['RMSE']:.5f} "
                    f"ECE={test_res['ECE']:.5f} | >24h AUC={test_res['gt24h']['AUC']:.4f} "
                    f"| skill>24h AUC={test_res['skill_gt24h']['AUC']:.4f} (ECE={test_res['skill_gt24h']['ECE']:.4f}) "
                    f"| Params={n_params_m:.3f}M | {elapsed:.1f}s\n",
                    flush=True,
                )

                detail = {
                    "dataset": args.dataset,
                    "model": m_name.upper(),
                    "seed": seed,
                    "device": str(device),
                    "params_m": round(n_params_m, 4),
                    "best_epoch": best_epoch,
                    "best_val_auc": best_val_auc,
                    "elapsed_sec": round(elapsed, 2),
                    "sec_per_epoch": round(sec_per_epoch, 2),
                    "meta": meta,
                    "test": test_res,
                }
                with open(detail_path, "w", encoding="utf-8") as f:
                    json.dump(detail, f, indent=2)

            rows.append({
                "Dataset": args.dataset,
                "Model": m_name.upper(),
                "Seed": seed,
                "BestEpoch": best_epoch,
                "Val_AUC": _round_or_nan(best_val_auc, 5),
                "Params_M": round(n_params_m, 3),
                "Sec_Epoch": round(sec_per_epoch, 2),
                "AUC": _round_or_nan(test_res["AUC"], 5),
                "ACC": _round_or_nan(test_res["ACC"], 5),
                "MAE": _round_or_nan(test_res["MAE"], 5),
                "RMSE": _round_or_nan(test_res["RMSE"], 5),
                "ECE": _round_or_nan(test_res["ECE"], 5),
                "Brier": _round_or_nan(test_res["Brier"], 5),
                "first_exp_AUC": _round_or_nan(test_res["first_exposure"]["AUC"], 5),
                "gt24h_AUC": _round_or_nan(test_res["gt24h"]["AUC"], 5),
                "gt24h_ECE": _round_or_nan(test_res["gt24h"]["ECE"], 5),
                "skill_gt24h_AUC": _round_or_nan(test_res["skill_gt24h"]["AUC"], 5),
                "skill_gt24h_ECE": _round_or_nan(test_res["skill_gt24h"]["ECE"], 5),
                "Sec": round(elapsed, 2),
            })
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    df_res = pd.DataFrame(rows)
    print(f"=== Causal-Aligned Baseline Summary ({args.dataset}) -> {csv_path} ===", flush=True)
    print(df_res.to_string(index=False), flush=True)
    if len(seeds) >= 2:
        agg = df_res.groupby("Model", sort=False)[
            ["AUC", "ACC", "RMSE", "ECE", "gt24h_AUC", "skill_gt24h_AUC", "skill_gt24h_ECE"]
        ].agg(["mean", "std"])
        print("\n=== Baseline Aggregated Mean / Std ===", flush=True)
        print(agg.to_string(), flush=True)


if __name__ == "__main__":
    main()
