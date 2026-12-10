# -*- coding: utf-8 -*-
"""
Experiment suite for strictly causal DDKC / DDKC-TFG (pilot, ablation, 5-seed significance).
"""
import argparse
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
    "DDKC-Base": {"use_forgetting": "False", "forgetting_mode": "adaptive", "use_sl": "True"},
    "DDKC-ZeroBase": {"use_forgetting": "True", "forgetting_mode": "zero_base", "use_sl": "True"},
    "DDKC-Global": {"use_forgetting": "True", "forgetting_mode": "global", "use_sl": "True"},
    "DDKC-TFG": {"use_forgetting": "True", "forgetting_mode": "adaptive", "use_sl": "True"},
    "DDKC-TFG-NoSL": {"use_forgetting": "True", "forgetting_mode": "adaptive", "use_sl": "False"},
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
        forgetting_init=cli_args.forgetting_init,
        forgetting_mode=vcfg["forgetting_mode"],
        interval_mode=cli_args.interval_mode,
        use_sl=vcfg["use_sl"],
        loss_ratio=dcfg["loss_ratio"],
        sl_steps=cli_args.sl_steps,
    )


def _flatten_summary(variant_name: str, summary: dict) -> dict:
    t = summary["test"]
    ls = t.get("lambda_stats") or {}
    return {
        "Dataset": summary["dataset"],
        "Variant": variant_name,
        "Seed": summary["seed"],
        "BestEpoch": summary["best_epoch"],
        "Val_AUC": round(summary["best_val_auc"], 5),
        "AUC": round(t["AUC"], 5),
        "ACC": round(t["ACC"], 5),
        "RMSE": round(t["RMSE"], 5),
        "ECE": round(t["ECE"], 5),
        "Brier": round(t["Brier"], 5),
        "gt24h_AUC": round(t["gt24h"]["AUC"], 5),
        "gt24h_ECE": round(t["gt24h"]["ECE"], 5),
        "skill_gt24h_AUC": round(t["skill_gt24h"]["AUC"], 5),
        "lam_mean": round(ls["mean"], 4) if "mean" in ls else float("nan"),
        "lam_std": round(ls["std"], 4) if "std" in ls else float("nan"),
        "lam_min": round(ls["min"], 4) if "min" in ls else float("nan"),
        "lam_max": round(ls["max"], 4) if "max" in ls else float("nan"),
        "Sec": summary["elapsed_sec"],
    }


def main():
    p = argparse.ArgumentParser(description="Run Causal DDKC-TFG Experiment Suite")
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
    p.add_argument("--fg_lr", type=float, default=1e-2)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--forgetting_init", type=float, default=-2.0)
    p.add_argument("--interval_mode", type=str, default="eff", choices=["eff", "skill", "prev"])
    p.add_argument("--sl_steps", type=int, default=10)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--save_root", type=str, default="save_causal")
    p.add_argument("--out_dir", type=str, default="runs_causal")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "pilot":
        variant_list = ["DDKC-Base", "DDKC-ZeroBase", "DDKC-Global", "DDKC-TFG"]
    elif args.mode == "ablation":
        variant_list = ["DDKC-Base", "DDKC-ZeroBase", "DDKC-Global", "DDKC-TFG", "DDKC-TFG-NoSL"]
    elif args.mode == "5seed":
        variant_list = ["DDKC-Base", "DDKC-TFG"]
    else:  # all
        variant_list = ["DDKC-Base", "DDKC-ZeroBase", "DDKC-Global", "DDKC-TFG", "DDKC-TFG-NoSL"]

    rows = []
    csv_path = os.path.join(args.out_dir, f"causal_{args.mode}_{args.dataset}.csv")
    for seed in seeds:
        for vname in variant_list:
            r_args = _make_run_args(args.dataset, vname, seed, args.save_root, args)
            summary = train_and_evaluate(r_args)
            rows.append(_flatten_summary(vname, summary))
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    print(f"\n=== Causal Results ({args.dataset}, mode={args.mode}) -> {csv_path} ===", flush=True)
    print(df.to_string(index=False), flush=True)

    agg = df.groupby("Variant", sort=False)[["AUC", "ACC", "RMSE", "ECE", "gt24h_AUC", "skill_gt24h_AUC"]].agg(["mean", "std"])
    print("\n=== Aggregated Mean / Std ===", flush=True)
    print(agg.to_string(), flush=True)

    if len(seeds) >= 2 and "DDKC-Base" in df["Variant"].values and "DDKC-TFG" in df["Variant"].values:
        b_df = df[df["Variant"] == "DDKC-Base"].sort_values("Seed")
        t_df = df[df["Variant"] == "DDKC-TFG"].sort_values("Seed")
        print(f"\n=== Paired Significance: DDKC-TFG vs DDKC-Base (n={len(seeds)} seeds) ===", flush=True)
        for m in ["AUC", "ACC", "RMSE", "ECE", "gt24h_AUC", "skill_gt24h_AUC"]:
            b = b_df[m].values
            t = t_df[m].values
            if np.isnan(b).any() or np.isnan(t).any():
                continue
            _, p_t = stats.ttest_rel(t, b)
            print(f"{m:15s} | Base={b.mean():.5f}+/-{b.std():.5f} | TFG={t.mean():.5f}+/-{t.std():.5f} | paired-t p={p_t:.4g}", flush=True)


if __name__ == "__main__":
    main()
