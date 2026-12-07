# -*- coding: utf-8 -*-
"""
SCI Q3 Experiment Suite for DDKC-TFG:
  1) 5-seed paired significance tests (DDKC Base vs DDKC-TFG: paired t-test & Wilcoxon p-values)
  2) Hyperparameter sensitivity (forgetting_init theta_c & loss_ratio alpha)
  3) Parameter count (M) & per-epoch / inference runtime profiling
"""
import argparse
import os
import re
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats


DATASET_DEFAULTS = {
    "assistments17": {"batch_size": 32, "num_epochs": 50, "loss_ratio": 0.7},
    "algebra05":     {"batch_size": 32, "num_epochs": 20, "loss_ratio": 0.9},
    "nips34":        {"batch_size": 16, "num_epochs": 80, "loss_ratio": 0.8},
}


def run_ddkc(dataset, use_fg, seed, savedir, batch_size, num_epochs, loss_ratio, forgetting_init=-3.0):
    os.makedirs(savedir, exist_ok=True)
    has_ckpt = os.path.exists(os.path.join(savedir, "model.pkl")) or os.path.exists(os.path.join(savedir, "model.pt"))
    cmd = [
        sys.executable, "run.py",
        "--dataset", dataset,
        "--eval", "True" if has_ckpt else "False",
        "--use_forgetting", str(use_fg),
        "--forgetting_init", str(forgetting_init),
        "--seed", str(seed),
        "--batch_size", str(batch_size),
        "--num_epochs", str(num_epochs),
        "--loss_ratio", str(loss_ratio),
        "--savedir", savedir,
    ]
    print(">>> Running:", " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout[-1500:])
        print(proc.stderr[-1500:])
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    out = proc.stdout

    def _grab(pattern, default=float("nan")):
        m = re.search(pattern, out)
        return float(m.group(1)) if m else default

    return {
        "AUC": _grab(r"AUC:\s*([0-9.]+)"),
        "ACC": _grab(r"ACC:\s*([0-9.]+)"),
        "MAE": _grab(r"MAE:\s*([0-9.]+)"),
        "RMSE": _grab(r"RMSE:\s*([0-9.]+)"),
        "gt24h_AUC": _grab(r"Stratum >24h.*?AUC=([0-9.]+)"),
        "gt24h_ACC": _grab(r"Stratum >24h.*?ACC=([0-9.]+)"),
        "Total_Sec": round(elapsed, 2),
    }


def run_5seed_stats(dataset, seeds=(0, 1, 2, 3, 4)):
    cfg = DATASET_DEFAULTS[dataset]
    rows = []
    for seed in seeds:
        base_res = run_ddkc(
            dataset, False, seed, f"save/sci_{dataset}_base_s{seed}",
            cfg["batch_size"], cfg["num_epochs"], cfg["loss_ratio"]
        )
        base_res.update({"Dataset": dataset, "Model": "DDKC_Base", "Seed": seed})
        rows.append(base_res)

        tfg_res = run_ddkc(
            dataset, True, seed, f"save/sci_{dataset}_tfg_s{seed}",
            cfg["batch_size"], cfg["num_epochs"], cfg["loss_ratio"], forgetting_init=-3.0
        )
        tfg_res.update({"Dataset": dataset, "Model": "DDKC_TFG", "Seed": seed})
        rows.append(tfg_res)

    df = pd.DataFrame(rows)
    df.to_csv(f"sci_5seed_{dataset}.csv", index=False)
    print(f"\n=== 5-Seed Results ({dataset}) ===")
    print(df.to_string(index=False))

    base_df = df[df["Model"] == "DDKC_Base"].sort_values("Seed")
    tfg_df = df[df["Model"] == "DDKC_TFG"].sort_values("Seed")
    print(f"\n=== Statistical Significance ({dataset}, n={len(seeds)} seeds) ===")
    for metric in ["AUC", "ACC", "RMSE", "gt24h_AUC", "gt24h_ACC"]:
        b = base_df[metric].values
        t = tfg_df[metric].values
        if np.isnan(b).any() or np.isnan(t).any():
            continue
        t_stat, p_t = stats.ttest_rel(t, b)
        try:
            _, p_w = stats.wilcoxon(t, b)
        except Exception:
            p_w = float("nan")
        print(
            f"{metric:10s} | Base={b.mean():.5f}±{b.std():.5f} | "
            f"TFG={t.mean():.5f}±{t.std():.5f} | paired t p={p_t:.4g}, Wilcoxon p={p_w:.4g}"
        )


def run_sensitivity(dataset):
    cfg = DATASET_DEFAULTS[dataset]
    rows = []
    # 1) theta_c init sensitivity
    for th in [-1.0, -2.0, -3.0, -4.0, -5.0]:
        res = run_ddkc(
            dataset, True, 0, f"save/sci_sens_{dataset}_th{th}",
            cfg["batch_size"], cfg["num_epochs"], cfg["loss_ratio"], forgetting_init=th
        )
        res.update({"Dataset": dataset, "Sweep": "forgetting_init", "Value": th})
        rows.append(res)

    # 2) loss_ratio alpha sensitivity
    for al in [0.5, 0.7, 0.8, 0.9]:
        res = run_ddkc(
            dataset, True, 0, f"save/sci_sens_{dataset}_al{al}",
            cfg["batch_size"], cfg["num_epochs"], al, forgetting_init=-3.0
        )
        res.update({"Dataset": dataset, "Sweep": "loss_ratio", "Value": al})
        rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(f"sci_sensitivity_{dataset}.csv", index=False)
    print(f"\n=== Sensitivity Results ({dataset}) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=list(DATASET_DEFAULTS.keys()))
    parser.add_argument("--mode", type=str, default="all", choices=["stats", "sensitivity", "all"])
    args = parser.parse_args()

    if args.mode in ("stats", "all"):
        run_5seed_stats(args.dataset)
    if args.mode in ("sensitivity", "all"):
        run_sensitivity(args.dataset)
