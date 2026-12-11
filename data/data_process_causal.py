# -*- coding: utf-8 -*-
"""
Leakage-free data pipeline for causal DDKC / DDKC-TFG.

Fixes w.r.t. data/data_process.py (original DDKC):
  1. Difficulty statistics (d_count, d_correct, d_skill_correct) are fitted on TRAINING users only.
     - test / validation rows are looked up in the training table (unseen items -> smoothed prior);
     - training rows use K-fold (by user) out-of-fold target encoding, so a row's own label (and the
       labels of the same student) never enter its own feature.
     The original code computed these statistics on the test set itself, including the current label.
  2. Past responses are exposed explicitly as r_{t-1} (prev_resp), so the model can actually trace knowledge.
  3. The forgetting interval is aligned with the target step: dt[t] = time(t) - time(t-1)
     (or time since the last attempt of the same concept), never the gap to the NEXT interaction.
  4. Train / validation split is done by user (no student shared between splits).
"""
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

SEQ_KEYS = (
    "item", "skill", "prev_item", "prev_skill", "prev_resp",
    "d", "prev_d", "dt_prev", "dt_skill", "rep_skill",
    "time_hr", "prev_time_hr", "label",
)


# ----------------------------------------------------------------------------------------------
# Difficulty statistics (target encoding without leakage)
# ----------------------------------------------------------------------------------------------
def fit_difficulty_stats(df):
    return {
        "global_mean": float(df["correct"].mean()),
        "item": df.groupby("item_id")["correct"].agg(["sum", "count"]),
        "skill": df.groupby("skill_id")["correct"].agg(["sum", "count"]),
    }


def _encode(df, stats, count_table, smoothing):
    g = stats["global_mean"]
    isum = df["item_id"].map(stats["item"]["sum"]).fillna(0.0).astype(float).values
    icnt = df["item_id"].map(stats["item"]["count"]).fillna(0.0).astype(float).values
    ssum = df["skill_id"].map(stats["skill"]["sum"]).fillna(0.0).astype(float).values
    scnt = df["skill_id"].map(stats["skill"]["count"]).fillna(0.0).astype(float).values
    # frequency feature: uses counts only (no labels) from the full training table
    cnt = df["item_id"].map(count_table).fillna(0.0).astype(float).values
    d_count = np.log1p(cnt) / np.log1p(max(float(count_table.max()), 1.0))
    d_correct = (isum + smoothing * g) / (icnt + smoothing)
    d_skill = (ssum + smoothing * g) / (scnt + smoothing)
    return np.stack([d_count, d_correct, d_skill], axis=1).astype(np.float32)


def add_difficulty_features(train_df, eval_dfs, n_folds=5, smoothing=5.0, seed=0):
    """Return (train_feats, [eval_feats...]) as float32 arrays aligned with the given dataframes."""
    count_table = train_df.groupby("item_id")["correct"].count()
    full_stats = fit_difficulty_stats(train_df)
    eval_feats = [_encode(df, full_stats, count_table, smoothing) for df in eval_dfs]

    rng = np.random.RandomState(seed)
    users = train_df["user_id"].unique()
    fold_of_user = pd.Series(rng.randint(0, n_folds, size=len(users)), index=users)
    folds = train_df["user_id"].map(fold_of_user).values
    train_feats = np.zeros((len(train_df), 3), dtype=np.float32)
    for k in range(n_folds):
        in_k = folds == k
        if not in_k.any():
            continue
        stats_k = fit_difficulty_stats(train_df[~in_k])
        train_feats[in_k] = _encode(train_df[in_k], stats_k, count_table, smoothing)
    return train_feats, eval_feats


# ----------------------------------------------------------------------------------------------
# Sequences
# ----------------------------------------------------------------------------------------------
def _time_features(ts, skills):
    n = len(ts)
    dt_prev = np.zeros(n, dtype=np.float32)
    if n > 1:
        dt_prev[1:] = np.clip(ts[1:] - ts[:-1], 0.0, None) / 3600.0
    # time since the previous attempt on the same concept (0 for the first attempt)
    dt_skill = np.zeros(n, dtype=np.float32)
    rep_skill = np.zeros(n, dtype=np.float32)
    last = {}
    counts = {}
    for i, (t, s) in enumerate(zip(ts, skills)):
        s_int = int(s)
        c = counts.get(s_int, 0)
        rep_skill[i] = float(c)
        counts[s_int] = c + 1
        if s_int in last:
            dt_skill[i] = max(0.0, float(t - last[s_int])) / 3600.0
        last[s_int] = t
    return dt_prev, dt_skill, rep_skill


def build_sequences(df, feats, max_length, interval="eff"):
    """Each element is a dict of 1-D tensors (one chunk of one student's sequence)."""
    has_ts = "timestamp" in df.columns
    df = df.reset_index(drop=True)
    seqs = []
    for _, idx in df.groupby("user_id", sort=False).indices.items():
        u = df.iloc[idx]
        d = feats[idx]
        if has_ts:
            order = np.argsort(u["timestamp"].values, kind="mergesort")
            u = u.iloc[order]
            d = d[order]
        items = u["item_id"].values.astype(np.int64) + 1
        skills = u["skill_id"].values.astype(np.int64) + 1
        labels = u["correct"].values.astype(np.int64)
        ts = u["timestamp"].values.astype(np.float64) if has_ts else np.zeros(len(u), dtype=np.float64)
        dt_prev, dt_skill, rep_skill = _time_features(ts, skills)
        if len(ts) > 0:
            time_hr = np.clip((ts - ts[0]) / 3600.0, 0.0, None).astype(np.float32)
            prev_time_hr = np.concatenate([[time_hr[0]], time_hr[:-1]]).astype(np.float32)
        else:
            time_hr = np.zeros(0, dtype=np.float32)
            prev_time_hr = np.zeros(0, dtype=np.float32)

        prev_item = np.concatenate([[0], items[:-1]])
        prev_skill = np.concatenate([[0], skills[:-1]])
        prev_resp = np.concatenate([[0], labels[:-1] + 1])  # 0 = none, 1 = wrong, 2 = correct
        prev_d = np.vstack([np.zeros((1, 3), dtype=np.float32), d[:-1]]) if len(d) > 0 else np.zeros((0, 3), dtype=np.float32)

        arrays = {
            "item": torch.from_numpy(items), "skill": torch.from_numpy(skills),
            "prev_item": torch.from_numpy(prev_item), "prev_skill": torch.from_numpy(prev_skill),
            "prev_resp": torch.from_numpy(prev_resp), "d": torch.from_numpy(d),
            "prev_d": torch.from_numpy(prev_d),
            "dt_prev": torch.from_numpy(dt_prev), "dt_skill": torch.from_numpy(dt_skill),
            "rep_skill": torch.from_numpy(rep_skill),
            "time_hr": torch.from_numpy(time_hr), "prev_time_hr": torch.from_numpy(prev_time_hr),
            "label": torch.from_numpy(labels),
        }
        for start in range(0, len(items), max_length):
            seqs.append({k: v[start:start + max_length] for k, v in arrays.items()})
    return seqs


def make_batches(seqs, batch_size, shuffle=False, rng=None):
    order = np.arange(len(seqs))
    if shuffle:
        (rng or np.random).shuffle(order)
    batches = []
    for k in range(0, len(order), batch_size):
        chunk = [seqs[i] for i in order[k:k + batch_size]]
        batch = {}
        for key in SEQ_KEYS:
            pad = -1 if key == "label" else 0
            batch[key] = pad_sequence([s[key] for s in chunk], batch_first=True, padding_value=pad)
        batches.append(batch)
    return batches


def load_dataset(data_dir, max_length=200, val_ratio=0.2, seed=0, interval="eff",
                 n_folds=5, smoothing=5.0, max_users=None):
    """Load train/test csv, split train users into train/val, build leakage-free features & sequences."""
    import os
    train_full = pd.read_csv(os.path.join(data_dir, "preprocessed_data_train.csv"), sep="\t")
    test_df = pd.read_csv(os.path.join(data_dir, "preprocessed_data_test.csv"), sep="\t")
    full_df = pd.read_csv(os.path.join(data_dir, "preprocessed_data.csv"), sep="\t",
                          usecols=["item_id", "skill_id"])
    num_items = int(full_df["item_id"].max() + 1)
    num_skills = int(full_df["skill_id"].max() + 1)

    rng = np.random.RandomState(seed)
    users = train_full["user_id"].unique()
    rng.shuffle(users)
    if max_users is not None:  # pilot runs only
        users = users[:max_users]
        test_users = test_df["user_id"].unique()[:max(1, int(max_users * 0.25))]
        test_df = test_df[test_df["user_id"].isin(test_users)]
    n_val = int(len(users) * val_ratio)
    val_df = train_full[train_full["user_id"].isin(users[:n_val])]
    train_df = train_full[train_full["user_id"].isin(users[n_val:])]

    tr_f, (va_f, te_f) = add_difficulty_features(train_df, [val_df, test_df], n_folds, smoothing, seed)
    data = {
        "train": build_sequences(train_df, tr_f, max_length, interval),
        "val": build_sequences(val_df, va_f, max_length, interval),
        "test": build_sequences(test_df, te_f, max_length, interval),
    }
    meta = {"num_items": num_items, "num_skills": num_skills,
            "n_train_users": int(train_df.user_id.nunique()), "n_val_users": int(val_df.user_id.nunique()),
            "n_test_users": int(test_df.user_id.nunique()),
            "n_train_rows": len(train_df), "n_val_rows": len(val_df), "n_test_rows": len(test_df)}
    return data, meta
