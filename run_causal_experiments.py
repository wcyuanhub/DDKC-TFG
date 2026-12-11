# -*- coding: utf-8 -*-
"""
Experiment suite for strictly causal DDKC / CM-TFG (pilot, Table 4 ablation, 5-seed significance).
"""
import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from run_causal import train_and_evaluate

DATASET_DEFAULTS = {
    "assistments17": {"batch_size": 64, "num_epochs": 30, "loss_ratio": 0.7},
    "algebra05": {"batch_size": 64, "num_epochs": 25, "loss_ratio": 0.9},
    "nips34": {"batch_size": 32, "num_epochs": 40, "loss_ratio": 0.8},
}

VARIANTS = {
    "DDKC-Base": {
        "use_forgetting": "False",
        "use_attn_decay": "False",
        "use_state_decay": "False",
        "param_scope": "concept",
        "use_stability": "False",
        "baseline_mode": "dual",
        "use_sl": "True",
    },
    "CM-TFG-ZeroBase": {
        "use_forgetting": "True",
        "use_attn_decay": "True",
        "use_state_decay": "True",
        "param_scope": "concept",
        "use_stability": "True",
        "baseline_mode": "zero",
        "use_sl": "True",
    },
    "CM-TFG-Global": {
        "use_forgetting": "True",
        "use_attn_decay": "True",
        "use_state_decay": "True",
        "param_scope": "global",
        "use_stability": "True",
        "baseline_mode": "dual",
        "use_sl": "True",
    },
    "CM-TFG-NoStability": {
        "use_forgetting": "True",
        "use_attn_decay": "True",
        "use_state_decay": "True",
        "param_scope": "concept",
        "use_stability": "False",
        "baseline_mode": "dual",
        "use_sl": "True",
    },
    "CM-TFG-NoAttnDecay": {  # Option 1 (CPS-TFG)
        "use_forgetting": "True",
        "use_attn_decay": "False",
        "use_state_decay": "True",
        "param_scope": "concept",
        "use_stability": "True",
        "baseline_mode": "dual",
        "use_sl": "True",
    },
    "CM-TFG-NoStateDecay": {  # Option 2 (TDA-TFG)
        "use_forgetting": "True",
        "use_attn_decay": "True",
        "use_state_decay": "False",
        "param_scope": "concept",
        "use_stability": "False",
        "baseline_mode": "dual",
        "use_sl": "True",
    },
    "CM-TFG": {  # Option 3 Full
        "use_forgetting": "True",
        "use_attn_decay": "True",
        "use_state_decay": "True",
        "param_scope": "concept",
        "use_stability": "True",
        "baseline_mode": "dual",
        "use_sl": "True",
    },
    "CM-TFG-NoSL": {
        "use_forgetting": "True",
        "use_attn_decay": "True",
        "use_state_decay": "True",
        "param_scope": "concept",
        "use_stability": "True",
        "baseline_mode": "dual",
        "use_sl": "False",
    },
}


def _make_run_args(dataset, variant_name, seed, save_root, cli_args):
    dcfg = DATASET_DEFAULTS[dataset]
    vcfg = VARIANTS[variant_name]
    bs = cli_args.batch_size or dcfg["batch_size"]
    epochs = cli_args.num_epochs or dcfg["num_epochs"]
    return SimpleNamespace(
        dataset=dataset,
        savedir=os.path.join(save_root, f"{dataset}_{variant_name}_s{seed}"),
        device=cli_args.device,
        seed=seed,
        num_epochs=epochs,
        batch_size=bs,
        max_length=cli_args.max_length,
        max_users=cli_args.max_users,
        embed_size=cli_args.embed_size,
        hidden_dim=cli_args.hidden_dim,
        num_heads=cli_args.num_heads,
        drop_prob=cli_args.drop_prob,
        lr=cli_args.lr,
        fg_lr=cli_args.fg_lr,
        grad_clip=10.0,
        patience=cli_args.patience,
        use_forgetting=vcfg["use_forgetting"],
        use_attn_decay=vcfg["use_attn_decay"],
        use_state_decay=vcfg["use_state_decay"],
        param_scope=vcfg["param_scope"],
        use_stability=vcfg["use_stability"],
        baseline_mode=vcfg["baseline_mode"],
        forgetting_init=cli_args.forgetting_init,
        stability_init=cli_args.stability_init,
        interval_mode=cli_args.interval_mode,
        use_sl=vcfg["use_sl"],
        loss_ratio=dcfg["loss_ratio"],
        sl_steps=cli_args.sl_steps,
    )


def _round_or_nan(val, ndigits=5):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    return round(float(val), ndigits)


def _flatten_summary(variant_name: str, summary: dict) -> dict:
    t = summary["test"]
    ls = t.get("lambda_stats") or {}
    bs = t.get("beta_stats") or {}
    return {
        "Dataset": summary["dataset"],
        "Variant": variant_name,
        "Seed": summary["seed"],
        "BestEpoch": summary["best_epoch"],
        "Val_AUC": _round_or_nan(summary["best_val_auc"], 5),
        "AUC": _round_or_nan(t["AUC"], 5),
        "ACC": _round_or_nan(t["ACC"], 5),
        "RMSE": _round_or_nan(t["RMSE"], 5),
        "ECE": _round_or_nan(t["ECE"], 5),
        "Brier": _round_or_nan(t["Brier"], 5),
        "first_exp_AUC": _round_or_nan(t["first_exposure"]["AUC"], 5),
        "gt24h_AUC": _round_or_nan(t["gt24h"]["AUC"], 5),
        "gt24h_ECE": _round_or_nan(t["gt24h"]["ECE"], 5),
        "skill_gt24h_AUC": _round_or_nan(t["skill_gt24h"]["AUC"], 5),
        "skill_gt24h_ECE": _round_or_nan(t["skill_gt24h"]["ECE"], 5),
        "lam_mean": _round_or_nan(ls.get("mean"), 4),
        "lam_std": _round_or_nan(ls.get("std"), 4),
        "lam_min": _round_or_nan(ls.get("min"), 4),
        "lam_max": _round_or_nan(ls.get("max"), 4),
        "beta_mean": _round_or_nan(bs.get("mean"), 4),
        "cross_alpha": _round_or_nan(t.get("cross_alpha"), 4),
        "Sec": summary["elapsed_sec"],
    }


def _print_paired_significance(df: pd.DataFrame, target: str, baseline: str, n_seeds: int):
    if n_seeds < 2 or target not in df["Variant"].values or baseline not in df["Variant"].values:
        return
    b_df = df[df["Variant"] == baseline].sort_values("Seed")
    t_df = df[df["Variant"] == target].sort_values("Seed")
    print(f"\n=== Paired Significance: {target} vs {baseline} (n={n_seeds} seeds) ===", flush=True)
    for m in ["AUC", "ACC", "RMSE", "ECE", "gt24h_AUC", "skill_gt24h_AUC", "skill_gt24h_ECE"]:
        b = b_df[m].values
        t = t_df[m].values
        if np.isnan(b).any() or np.isnan(t).any():
            continue
        _, p_t = stats.ttest_rel(t, b)
        print(
            f"{m:16s} | {baseline}={b.mean():.5f}+/-{b.std():.5f} | {target}={t.mean():.5f}+/-{t.std():.5f} | paired-t p={p_t:.4g}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description="Run Causal CM-TFG Experiment Suite")
    p.add_argument("--dataset", type=str, required=True, choices=list(DATASET_DEFAULTS.keys()))
    p.add_argument("--mode", type=str, default="pilot", choices=["pilot", "ablation", "5seed", "all"])
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--max_users", type=int, default=None)
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--max_length", type=int, default=200)
    p.add_argument("--embed_size", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--drop_prob", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--fg_lr", type=float, default=5e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--forgetting_init", type=float, default=-2.0)
    p.add_argument("--stability_init", type=float, default=-1.5)
    p.add_argument("--interval_mode", type=str, default="skill", choices=["skill", "eff", "prev"])
    p.add_argument("--sl_steps", type=int, default=10)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--save_root", type=str, default="save_causal_cm_tfg")
    p.add_argument("--out_dir", type=str, default="runs_causal")
    p.add_argument("--skip_existing", action="store_true", help="Resume by loading existing metrics.json instead of retraining")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "pilot":
        variant_list = [
            "DDKC-Base",
            "CM-TFG-ZeroBase",
            "CM-TFG-Global",
            "CM-TFG-NoStability",
            "CM-TFG-NoAttnDecay",
            "CM-TFG",
        ]
    elif args.mode in ("ablation", "all"):
        variant_list = [
            "DDKC-Base",
            "CM-TFG-ZeroBase",
            "CM-TFG-Global",
            "CM-TFG-NoStability",
            "CM-TFG-NoAttnDecay",
            "CM-TFG-NoStateDecay",
            "CM-TFG",
            "CM-TFG-NoSL",
        ]
    else:  # 5seed
        variant_list = ["DDKC-Base", "CM-TFG-NoAttnDecay", "CM-TFG"]

    rows = []
    csv_path = os.path.join(args.out_dir, f"causal_{args.mode}_{args.dataset}.csv")
    for seed in seeds:
        for vname in variant_list:
            r_args = _make_run_args(args.dataset, vname, seed, args.save_root, args)
            metrics_path = os.path.join(r_args.savedir, "metrics.json")
            if args.skip_existing and os.path.isfile(metrics_path):
                with open(metrics_path, "r", encoding="utf-8") as f:
                    summary = json.load(f)
                print(
                    f"[RESUME] Skipping existing {args.dataset} | {vname} | s={seed} "
                    f"(AUC={summary['test']['AUC']:.5f})",
                    flush=True,
                )
            else:
                summary = train_and_evaluate(r_args)
            rows.append(_flatten_summary(vname, summary))
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    print(f"\n=== Causal CM-TFG Results ({args.dataset}, mode={args.mode}) -> {csv_path} ===", flush=True)
    print(df.to_string(index=False), flush=True)

    agg = df.groupby("Variant", sort=False)[
        ["AUC", "ACC", "RMSE", "ECE", "gt24h_AUC", "skill_gt24h_AUC", "skill_gt24h_ECE"]
    ].agg(["mean", "std"])
    print("\n=== Aggregated Mean / Std ===", flush=True)
    print(agg.to_string(), flush=True)

    _print_paired_significance(df, "CM-TFG", "DDKC-Base", len(seeds))
    _print_paired_significance(df, "CM-TFG", "CM-TFG-Global", len(seeds))


if __name__ == "__main__":
    main()
