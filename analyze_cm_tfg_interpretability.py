# -*- coding: utf-8 -*-
"""
Quantitative interpretability validator for CM-TFG (Coupled Dual-Stage Conceptual Memory Forgetting Gate).

Tests statistical alignment (Spearman rho & Pearson r with p-values) between learned per-concept
parameters and empirical dataset forgetting / consolidation / accuracy statistics:
  1. Learned decay rate lambda_c vs empirical long-gap forgetting drop:
       Delta_Acc_c = Acc_c(prev_same=1, dt_skill <= 1h) - Acc_c(prev_same=1, dt_skill > 24h)
  2. Learned consolidation rate beta_c vs empirical repetition consolidation gain:
       Gain_c = Acc_c(dt_skill > 24h, rep_skill >= 5) - Acc_c(dt_skill > 24h, 1 <= rep_skill < 5)
  3. Learned concept baseline b_c (readout logit & L2 norm) vs empirical concept mean accuracy.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

from models.model_ddkc_causal import CausalDDKC


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    n = int(len(xv))
    if n < 3 or np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return {
            "n": n,
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "pearson_r": float("nan"),
            "pearson_p": float("nan"),
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s_rho, s_p = stats.spearmanr(xv, yv)
        p_r, p_p = stats.pearsonr(xv, yv)
    return {
        "n": n,
        "spearman_rho": float(s_rho),
        "spearman_p": float(s_p),
        "pearson_r": float(p_r),
        "pearson_p": float(p_p),
    }


def compute_empirical_concept_stats(
    df: pd.DataFrame,
    min_short: int = 10,
    min_long: int = 10,
) -> pd.DataFrame:
    """Compute per-concept empirical accuracy, long-gap forgetting drop, and repetition consolidation gain."""
    cols = [
        "skill_id", "n_total", "mean_acc",
        "n_short_after_corr", "acc_short_after_corr",
        "n_long_after_corr", "acc_long_after_corr",
        "forgetting_drop",
        "n_long_low_rep", "acc_long_low_rep",
        "n_long_high_rep", "acc_long_high_rep",
        "consolidation_gain",
    ]
    if len(df) == 0:
        return pd.DataFrame(columns=cols)

    work = df[["user_id", "skill_id", "correct"]].copy()
    work["timestamp"] = df["timestamp"].astype(np.float64) if "timestamp" in df.columns else 0.0
    work = work.sort_values(["user_id", "skill_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    grp = work.groupby(["user_id", "skill_id"], sort=False)
    work["rep_skill"] = grp.cumcount().astype(np.int64)
    prev_ts = grp["timestamp"].shift(1)
    work["dt_skill"] = np.clip((work["timestamp"] - prev_ts).fillna(0.0).values / 3600.0, 0.0, None)
    work["prev_same_correct"] = grp["correct"].shift(1).fillna(-1).astype(np.int64)

    rows = []
    for skill_id, g in work.groupby("skill_id", sort=True):
        corr = g["correct"].values.astype(np.float64)
        dt = g["dt_skill"].values
        rep = g["rep_skill"].values
        prev_c = g["prev_same_correct"].values

        short_mask = (prev_c == 1) & (rep > 0) & (dt <= 1.0)
        long_mask = (prev_c == 1) & (rep > 0) & (dt > 24.0)
        n_short = int(short_mask.sum())
        n_long = int(long_mask.sum())
        acc_short = float(corr[short_mask].mean()) if n_short >= min_short else float("nan")
        acc_long = float(corr[long_mask].mean()) if n_long >= min_long else float("nan")
        forgetting_drop = (
            float(acc_short - acc_long)
            if (np.isfinite(acc_short) and np.isfinite(acc_long))
            else float("nan")
        )

        low_rep_mask = (rep >= 1) & (rep < 5) & (dt > 24.0)
        high_rep_mask = (rep >= 5) & (dt > 24.0)
        n_low = int(low_rep_mask.sum())
        n_high = int(high_rep_mask.sum())
        acc_low = float(corr[low_rep_mask].mean()) if n_low >= min_long else float("nan")
        acc_high = float(corr[high_rep_mask].mean()) if n_high >= min_long else float("nan")
        consolidation_gain = (
            float(acc_high - acc_low)
            if (np.isfinite(acc_high) and np.isfinite(acc_low))
            else float("nan")
        )

        rows.append({
            "skill_id": int(skill_id),
            "n_total": int(len(corr)),
            "mean_acc": float(corr.mean()),
            "n_short_after_corr": n_short,
            "acc_short_after_corr": acc_short,
            "n_long_after_corr": n_long,
            "acc_long_after_corr": acc_long,
            "forgetting_drop": forgetting_drop,
            "n_long_low_rep": n_low,
            "acc_long_low_rep": acc_low,
            "n_long_high_rep": n_high,
            "acc_long_high_rep": acc_high,
            "consolidation_gain": consolidation_gain,
        })
    return pd.DataFrame(rows, columns=cols)


@torch.no_grad()
def evaluate_interpretability_correlations(
    model: CausalDDKC,
    df: pd.DataFrame,
    min_short: int = 10,
    min_long: int = 10,
    return_table: bool = False,
):
    """Evaluate Spearman/Pearson alignment between learned CM-TFG parameters and empirical concept stats."""
    was_training = model.training
    model.eval()
    try:
        gate = model.forget_gate
        num_skills = gate.num_skills

        if gate.param_scope == "global":
            lam_vec = torch.full((num_skills,), float(F.softplus(gate.global_decay).item()))
            beta_vec = torch.full(
                (num_skills,),
                float(F.softplus(gate.global_stability).item()) if gate.use_stability else 0.0,
            )
            b_mat = gate.global_baseline.view(1, gate.hidden_dim).expand(num_skills, gate.hidden_dim).detach().cpu()
        else:
            lam_vec = F.softplus(gate.decay_rate.weight[1:]).detach().cpu().view(-1)
            if gate.use_stability:
                beta_vec = F.softplus(gate.stability_rate.weight[1:]).detach().cpu().view(-1)
            else:
                beta_vec = torch.zeros(num_skills)
            b_mat = gate.concept_baseline.weight[1:].detach().cpu()

        # Project concept baseline b_c through the model readout head with zero query
        device = next(model.parameters()).device
        b_dev = b_mat.to(device)
        mastery_b = model.ffn(b_dev + F.relu(model.lin_sl(b_dev)))
        zero_e = torch.zeros_like(mastery_b)
        b_logit = model.lin_out(torch.cat([mastery_b, zero_e], dim=-1)).squeeze(-1).detach().cpu().numpy()
        b_norm = torch.norm(b_mat, dim=-1).numpy()

        param_df = pd.DataFrame({
            "skill_id": np.arange(num_skills, dtype=np.int64),
            "lambda_c": lam_vec.numpy(),
            "beta_c": beta_vec.numpy(),
            "baseline_norm": b_norm,
            "baseline_logit": b_logit,
        })

        stats_df = compute_empirical_concept_stats(df, min_short=min_short, min_long=min_long)
        merged = pd.merge(stats_df, param_df, on="skill_id", how="inner")

        lam_corr = _safe_corr(merged["lambda_c"].values, merged["forgetting_drop"].values)
        beta_corr = _safe_corr(merged["beta_c"].values, merged["consolidation_gain"].values)
        base_logit_corr = _safe_corr(merged["baseline_logit"].values, merged["mean_acc"].values)
        base_norm_corr = _safe_corr(merged["baseline_norm"].values, merged["mean_acc"].values)

        pstats = gate.get_parameter_stats() if model.use_forgetting else {}
        report = {
            "n_concepts_total": int(len(merged)),
            "n_concepts_forgetting": int(lam_corr["n"]),
            "n_concepts_consolidation": int(beta_corr["n"]),
            "lambda_vs_forgetting_drop": lam_corr,
            "beta_vs_consolidation_gain": beta_corr,
            "baseline_vs_mean_acc": {
                **base_logit_corr,
                "readout_logit": base_logit_corr,
                "l2_norm": base_norm_corr,
            },
            "parameter_stats": pstats,
        }
        if return_table:
            return report, merged
        return report
    finally:
        if was_training:
            model.train()


def _load_model_from_savedir(savedir: str, device: torch.device) -> tuple:
    metrics_path = os.path.join(savedir, "metrics.json")
    ckpt_path = os.path.join(savedir, "model.pt")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    meta = metrics["meta"]
    model = CausalDDKC(
        num_items=meta["num_items"],
        num_skills=meta["num_skills"],
        embed_size=metrics.get("embed_size", 128),
        hidden_dim=metrics.get("hidden_dim", 128),
        num_heads=metrics.get("num_heads", 8),
        drop_prob=metrics.get("drop_prob", 0.2),
        use_forgetting=metrics.get("use_forgetting", True),
        forgetting_init=metrics.get("forgetting_init", -2.0),
        stability_init=metrics.get("stability_init", -1.5),
        use_attn_decay=metrics.get("use_attn_decay", True),
        use_state_decay=metrics.get("use_state_decay", True),
        param_scope=metrics.get("param_scope", "concept"),
        use_stability=metrics.get("use_stability", True),
        baseline_mode=metrics.get("baseline_mode", "dual"),
        interval_mode=metrics.get("interval_mode", "skill"),
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return model, metrics


def main():
    p = argparse.ArgumentParser(description="Analyze CM-TFG Parameter Interpretability")
    p.add_argument("--savedir", type=str, required=True, help="Directory with metrics.json and model.pt")
    p.add_argument("--split", type=str, default="test", choices=["train", "test", "both"])
    p.add_argument("--min_short", type=int, default=10)
    p.add_argument("--min_long", type=int, default=10)
    args = p.parse_args()

    device = torch.device("cpu")
    model, metrics = _load_model_from_savedir(args.savedir, device)
    dataset = metrics["dataset"]
    data_dir = os.path.join("data", dataset)

    dfs = []
    if args.split in ("train", "both"):
        dfs.append(pd.read_csv(os.path.join(data_dir, "preprocessed_data_train.csv"), sep="\t"))
    if args.split in ("test", "both"):
        dfs.append(pd.read_csv(os.path.join(data_dir, "preprocessed_data_test.csv"), sep="\t"))
    df = pd.concat(dfs, ignore_index=True)

    report, merged = evaluate_interpretability_correlations(
        model, df, min_short=args.min_short, min_long=args.min_long, return_table=True
    )
    report["savedir"] = args.savedir
    report["dataset"] = dataset
    report["split"] = args.split
    report["min_short"] = args.min_short
    report["min_long"] = args.min_long

    out_json = os.path.join(args.savedir, "interpretability.json")
    out_csv = os.path.join(args.savedir, "concept_params.csv")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    merged.to_csv(out_csv, index=False)

    print(f"=== CM-TFG Interpretability Report ({dataset}, split={args.split}) ===", flush=True)
    for label, entry in [
        ("lambda_c vs forgetting_drop", report["lambda_vs_forgetting_drop"]),
        ("beta_c vs consolidation_gain", report["beta_vs_consolidation_gain"]),
        ("baseline_logit vs mean_acc", report["baseline_vs_mean_acc"]["readout_logit"]),
        ("baseline_norm vs mean_acc", report["baseline_vs_mean_acc"]["l2_norm"]),
    ]:
        print(
            f"{label:30s} | n={entry['n']:3d} | Spearman rho={entry['spearman_rho']:+.4f} (p={entry['spearman_p']:.4g}) "
            f"| Pearson r={entry['pearson_r']:+.4f} (p={entry['pearson_p']:.4g})",
            flush=True,
        )
    valid_drop = merged[merged["forgetting_drop"].notna()].sort_values("lambda_c", ascending=False)
    if len(valid_drop) > 0:
        cols_show = ["skill_id", "n_total", "mean_acc", "forgetting_drop", "lambda_c", "beta_c", "baseline_logit"]
        print("\nTop-5 highest learned lambda_c (with empirical forgetting_drop):", flush=True)
        print(valid_drop[cols_show].head(5).to_string(index=False), flush=True)
        print("\nBottom-5 lowest learned lambda_c (with empirical forgetting_drop):", flush=True)
        print(valid_drop[cols_show].tail(5).to_string(index=False), flush=True)
    print(f"\nSaved: {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
