# -*- coding: utf-8 -*-
"""
SCI Q3 Experiment Suite for DDKC-TFG:
  1) 5-seed paired significance tests (DDKC Base vs DDKC-TFG: paired t-test & Wilcoxon p-values)
  2) Hyperparameter sensitivity (forgetting_init theta_c & loss_ratio alpha)
  3) Safe checkpoint resume (.done marker), live 1-line-per-epoch logs, and Google Drive output support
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
    done_flag = os.path.join(savedir, ".done")
    has_ckpt = (
        os.path.exists(done_flag)
        and (os.path.exists(os.path.join(savedir, "model.pkl")) or os.path.exists(os.path.join(savedir, "model.pt")))
    )
    cmd = [
        sys.executable, "-u", "run.py",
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
    print(">>> Running:", " ".join(cmd), flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    lines = []
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env
    )
    for line in proc.stdout:
        lines.append(line)
        stripped = line.strip()
        # Skip tqdm progress bar lines only (do NOT drop lines containing ' | lambda')
        if "it/s" in stripped or "%|" in stripped or "s/it" in stripped:
            continue
        if any(k in stripped for k in (
            "Epoch", "Val AUC", "AUC:", "ACC:", "MAE:", "RMSE:",
            "Stratum", "Learned", "Prelevel", "Begin Evaluation", "Traceback", "Error", "Exception"
        )):
            print(stripped, flush=True)
    proc.wait()
    elapsed = time.time() - t0
    out = "".join(lines)
    if proc.returncode != 0:
        print(out[-2000:], flush=True)
        raise RuntimeError(f"Command failed (code={proc.returncode}): {' '.join(cmd)}")

    # Mark this checkpoint as fully trained & evaluated
    with open(done_flag, "w") as f:
        f.write("done\n")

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


def run_5seed_stats(dataset, seeds, save_root, out_dir):
    cfg = DATASET_DEFAULTS[dataset]
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"sci_5seed_{dataset}.csv")
    rows = []
    for seed in seeds:
        base_res = run_ddkc(
            dataset, False, seed, os.path.join(save_root, f"sci_{dataset}_base_s{seed}"),
            cfg["batch_size"], cfg["num_epochs"], cfg["loss_ratio"]
        )
        base_res.update({"Dataset": dataset, "Model": "DDKC_Base", "Seed": seed})
        rows.append(base_res)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        tfg_res = run_ddkc(
            dataset, True, seed, os.path.join(save_root, f"sci_{dataset}_tfg_s{seed}"),
            cfg["batch_size"], cfg["num_epochs"], cfg["loss_ratio"], forgetting_init=-3.0
        )
        tfg_res.update({"Dataset": dataset, "Model": "DDKC_TFG", "Seed": seed})
        rows.append(tfg_res)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    print(f"\n=== 5-Seed Results ({dataset}) -> saved to {csv_path} ===", flush=True)
    print(df.to_string(index=False), flush=True)

    base_df = df[df["Model"] == "DDKC_Base"].sort_values("Seed")
    tfg_df = df[df["Model"] == "DDKC_TFG"].sort_values("Seed")
    if len(seeds) >= 2:
        print(f"\n=== Statistical Significance ({dataset}, n={len(seeds)} seeds) ===", flush=True)
        for metric in ["AUC", "ACC", "RMSE", "gt24h_AUC", "gt24h_ACC"]:
            b = base_df[metric].values
            t = tfg_df[metric].values
            if np.isnan(b).any() or np.isnan(t).any():
                continue
            _, p_t = stats.ttest_rel(t, b)
            try:
                _, p_w = stats.wilcoxon(t, b)
            except Exception:
                p_w = float("nan")
            print(
                f"{metric:10s} | Base={b.mean():.5f}±{b.std():.5f} | "
                f"TFG={t.mean():.5f}±{t.std():.5f} | paired t p={p_t:.4g}, Wilcoxon p={p_w:.4g}",
                flush=True
            )


def run_sensitivity(dataset, save_root, out_dir):
    cfg = DATASET_DEFAULTS[dataset]
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"sci_sensitivity_{dataset}.csv")
    rows = []
    for th in [-1.0, -2.0, -3.0, -4.0, -5.0]:
        res = run_ddkc(
            dataset, True, 0, os.path.join(save_root, f"sci_sens_{dataset}_th{th}"),
            cfg["batch_size"], cfg["num_epochs"], cfg["loss_ratio"], forgetting_init=th
        )
        res.update({"Dataset": dataset, "Sweep": "forgetting_init", "Value": th})
        rows.append(res)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    for al in [0.5, 0.7, 0.8, 0.9]:
        res = run_ddkc(
            dataset, True, 0, os.path.join(save_root, f"sci_sens_{dataset}_al{al}"),
            cfg["batch_size"], cfg["num_epochs"], al, forgetting_init=-3.0
        )
        res.update({"Dataset": dataset, "Sweep": "loss_ratio", "Value": al})
        rows.append(res)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(rows)
    print(f"\n=== Sensitivity Results ({dataset}) -> saved to {csv_path} ===", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=list(DATASET_DEFAULTS.keys()))
    parser.add_argument("--mode", type=str, default="all", choices=["stats", "sensitivity", "all"])
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--save_root", type=str, default="save")
    parser.add_argument("--out_dir", type=str, default=".")
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    if args.mode in ("stats", "all"):
        run_5seed_stats(args.dataset, seeds=seeds, save_root=args.save_root, out_dir=args.out_dir)
    if args.mode in ("sensitivity", "all"):
        run_sensitivity(args.dataset, save_root=args.save_root, out_dir=args.out_dir)
