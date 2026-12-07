# -*- coding: utf-8 -*-
"""
Unified baseline runner (DKT, DKT-Forgetting, DKVMN, SAKT, AKT, FoLiBiKT)
on the exact same preprocessed_data_train.csv / preprocessed_data_test.csv splits as DDKC.
"""
import argparse
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from torch.nn.utils.rnn import pad_sequence


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sequences(dataset: str, max_length: int):
    train_df = pd.read_csv(os.path.join("data", dataset, "preprocessed_data_train.csv"), sep="\t")
    test_df = pd.read_csv(os.path.join("data", dataset, "preprocessed_data_test.csv"), sep="\t")
    full_df = pd.read_csv(os.path.join("data", dataset, "preprocessed_data.csv"), sep="\t")
    num_items = int(full_df["item_id"].max() + 1)
    num_skills = int(full_df["skill_id"].max() + 1)

    def _df_to_chunks(df):
        chunks = []
        has_ts = "timestamp" in df.columns
        for _, u_df in df.groupby("user_id", sort=False):
            items = torch.tensor(u_df["item_id"].values, dtype=torch.long) + 1
            skills = torch.tensor(u_df["skill_id"].values, dtype=torch.long) + 1
            labels = torch.tensor(u_df["correct"].values, dtype=torch.long)
            if has_ts:
                ts = torch.tensor(u_df["timestamp"].values, dtype=torch.float32)
                dt = torch.zeros_like(ts)
                if len(ts) > 1:
                    dt[1:] = torch.clamp(ts[1:] - ts[:-1], min=0.0) / 3600.0
            else:
                ts = torch.arange(len(items), dtype=torch.float32)
                dt = torch.zeros(len(items), dtype=torch.float32)

            # Same-concept elapsed time (hours) & cumulative repeat count
            dt_skill = torch.zeros(len(items), dtype=torch.float32)
            rep_cnt = torch.zeros(len(items), dtype=torch.float32)
            last_ts_by_skill = {}
            cnt_by_skill = {}
            sk_np = skills.numpy()
            ts_np = ts.numpy()
            for idx_step, sk_val in enumerate(sk_np):
                c = cnt_by_skill.get(int(sk_val), 0)
                rep_cnt[idx_step] = float(c)
                cnt_by_skill[int(sk_val)] = c + 1
                if int(sk_val) in last_ts_by_skill:
                    dt_skill[idx_step] = max(0.0, float(ts_np[idx_step] - last_ts_by_skill[int(sk_val)])) / 3600.0
                last_ts_by_skill[int(sk_val)] = ts_np[idx_step]

            prev_skills = torch.cat((torch.zeros(1, dtype=torch.long), skills[:-1]))
            prev_items = torch.cat((torch.zeros(1, dtype=torch.long), items[:-1]))
            prev_labels = torch.cat((torch.zeros(1, dtype=torch.long), labels[:-1]))

            for ps, pi, pl, cs, ci, cl, d, ds, rc in zip(
                torch.split(prev_skills, max_length),
                torch.split(prev_items, max_length),
                torch.split(prev_labels, max_length),
                torch.split(skills, max_length),
                torch.split(items, max_length),
                torch.split(labels, max_length),
                torch.split(dt, max_length),
                torch.split(dt_skill, max_length),
                torch.split(rep_cnt, max_length),
            ):
                chunks.append((ps, pi, pl, cs, ci, cl, d, ds, rc))
        return chunks

    train_all = _df_to_chunks(train_df)
    random.shuffle(train_all)
    split = int(0.8 * len(train_all))
    train_data, val_data = train_all[:split], train_all[split:]
    test_data = _df_to_chunks(test_df)
    return train_data, val_data, test_data, num_items, num_skills


def make_batches(data, batch_size: int, randomize: bool):
    if randomize:
        random.shuffle(data)
    batches = []
    for k in range(0, len(data), batch_size):
        b = data[k:k + batch_size]
        ps, pi, pl, cs, ci, cl, d, ds, rc = zip(*b)
        batches.append((
            pad_sequence(ps, batch_first=True, padding_value=0),
            pad_sequence(pi, batch_first=True, padding_value=0),
            pad_sequence(pl, batch_first=True, padding_value=0),
            pad_sequence(cs, batch_first=True, padding_value=0),
            pad_sequence(ci, batch_first=True, padding_value=0),
            pad_sequence(cl, batch_first=True, padding_value=-1),
            pad_sequence(d, batch_first=True, padding_value=0.0),
            pad_sequence(ds, batch_first=True, padding_value=0.0),
            pad_sequence(rc, batch_first=True, padding_value=0.0),
        ))
    return batches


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
        t_feat = torch.stack([
            torch.log1p(torch.clamp(dt, min=0.0)),
            torch.log1p(torch.clamp(dt_skill, min=0.0)),
            torch.log1p(torch.clamp(rep_cnt, min=0.0)),
        ], dim=-1)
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
        attn_out, _ = self.attn(q, kv, kv, attn_mask=causal_mask)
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


def evaluate(model, batches, device):
    model.eval()
    preds, trues, dts = [], [], []
    with torch.no_grad():
        for ps, pi, pl, cs, ci, cl, dt, ds, rc in batches:
            logits = model(
                ps.to(device), pi.to(device), pl.to(device), cs.to(device), ci.to(device),
                dt=dt.to(device), dt_skill=ds.to(device), rep_cnt=rc.to(device)
            )
            mask = cl >= 0
            preds.append(torch.sigmoid(logits[mask]).cpu().numpy())
            trues.append(cl[mask].cpu().numpy())
            dts.append(dt[mask].cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    all_dt = np.concatenate(dts)
    auc = roc_auc_score(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred.round())
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    long_m = all_dt > 24.0
    auc_24 = roc_auc_score(y_true[long_m], y_pred[long_m]) if long_m.sum() > 0 else float("nan")
    acc_24 = accuracy_score(y_true[long_m], y_pred[long_m].round()) if long_m.sum() > 0 else float("nan")
    return auc, acc, mae, rmse, auc_24, acc_24


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--models", type=str, default="dkt,dkt_f,dkvmn,sakt,akt,folibikt")
    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--out_dir", type=str, default=".")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    rows = []
    for m_name in model_names:
        set_seed(args.seed)
        train_data, val_data, test_data, num_items, num_skills = load_sequences(args.dataset, args.max_length)
        val_batches = make_batches(val_data, args.batch_size, randomize=False)
        test_batches = make_batches(test_data, args.batch_size, randomize=False)

        model = build_model(m_name, num_items, num_skills, args.max_length).to(device)
        n_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        bce = nn.BCEWithLogitsLoss()

        best_val_auc, best_state, wait = -1.0, None, 0
        t_start = time.time()
        epochs_run = 0
        for epoch in range(1, args.num_epochs + 1):
            epochs_run = epoch
            model.train()
            train_batches = make_batches(train_data, args.batch_size, randomize=True)
            for ps, pi, pl, cs, ci, cl, dt, ds, rc in train_batches:
                opt.zero_grad()
                logits = model(
                    ps.to(device), pi.to(device), pl.to(device), cs.to(device), ci.to(device),
                    dt=dt.to(device), dt_skill=ds.to(device), rep_cnt=rc.to(device)
                )
                mask = cl.to(device) >= 0
                loss = bce(logits[mask], cl.to(device)[mask].float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()

            val_auc, val_acc, *_ = evaluate(model, val_batches, device)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            print(f"[{args.dataset} | {m_name.upper()}] Epoch {epoch}/{args.num_epochs} Val AUC={val_auc:.4f} ACC={val_acc:.4f}")
            if wait >= args.patience:
                print(f"Early stopping {m_name.upper()} at epoch {epoch}.")
                break
        sec_per_epoch = (time.time() - t_start) / max(1, epochs_run)

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        auc, acc, mae, rmse, auc_24, acc_24 = evaluate(model, test_batches, device)
        print(f"==> {m_name.upper()} Test ({args.dataset}): AUC={auc:.5f}, ACC={acc:.5f}, MAE={mae:.5f}, RMSE={rmse:.5f}, >24h AUC={auc_24:.4f}, >24h ACC={acc_24:.4f}, Params={n_params_m:.3f}M, EpochTime={sec_per_epoch:.2f}s\n")
        rows.append({
            "Dataset": args.dataset, "Model": m_name.upper(),
            "Params_M": round(n_params_m, 3), "Sec_Epoch": round(sec_per_epoch, 2),
            "AUC": round(auc, 5), "ACC": round(acc, 5),
            "MAE": round(mae, 5), "RMSE": round(rmse, 5),
            "gt24h_AUC": round(auc_24, 4), "gt24h_ACC": round(acc_24, 4),
        })

    df_res = pd.DataFrame(rows)
    print("=== Baseline Summary ===")
    print(df_res.to_string(index=False))
    os.makedirs(args.out_dir, exist_ok=True)
    df_res.to_csv(os.path.join(args.out_dir, f"baseline_results_{args.dataset}.csv"), index=False)


if __name__ == "__main__":
    main()
