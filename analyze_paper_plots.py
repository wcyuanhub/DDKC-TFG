# -*- coding: utf-8 -*-
"""
Generate interpretability & calibration figures from saved DDKC / DDKC-TFG checkpoints.
Outputs 300-DPI PNG figures and calibration_metrics.csv into --out_dir.
"""
import argparse
import os
import sys

_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--save_root", type=str, default="/content/drive/MyDrive/DDKC_runs/save")
_pre_parser.add_argument("--out_dir", type=str, default="/content/drive/MyDrive/DDKC_runs/figures")
_cli_args, _ = _pre_parser.parse_known_args()

# Reset sys.argv before importing utils.config (which runs parser.parse_args at import time)
sys.argv = [sys.argv[0]]

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

from data.data_process import get_data, data_level_out
from models.model_ddkc import DDKC
from train_ddkc import prepare_batches, _unpack_batch
from utils.config import args


plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "SimHei"]


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs, bin_confs, bin_counts = [], [], []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
            bin_accs.append(acc)
            bin_confs.append(conf)
        else:
            bin_accs.append(np.nan)
            bin_confs.append((lo + hi) / 2.0)
    return ece, np.array(bin_confs), np.array(bin_accs), np.array(bin_counts)


def load_and_eval(dataset, ckpt_dir, use_forgetting, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.dataset = dataset
    args.batch_size = batch_size
    args.use_forgetting = "True" if use_forgetting else "False"
    args.forgetting_mode = "adaptive"
    args.eval = "True"

    full_df = pd.read_csv(os.path.join("data", dataset, "preprocessed_data.csv"), sep="\t")
    num_items = int(full_df["item_id"].max() + 1)
    num_skills = int(full_df["skill_id"].max() + 1)

    pkl_path = os.path.join(ckpt_dir, "dataset.pkl")
    if os.path.exists(pkl_path):
        test_df = torch.load(pkl_path, weights_only=False)
    else:
        prelevel_test = os.path.join("data", dataset, "prelevel_data_test.csv")
        if os.path.exists(prelevel_test):
            test_df = pd.read_csv(prelevel_test, sep="\t")
        else:
            test_df = pd.read_csv(os.path.join("data", dataset, "preprocessed_data_test.csv"), sep="\t")
            test_df = data_level_out(test_df, mode="test")

    test_data, _ = get_data(test_df, args.max_length, train_split=1.0, randomize=False)
    test_batches = prepare_batches(test_data, batch_size, randomize=False)

    model = DDKC(
        num_items, num_skills, args.embed_size, args.num_attn_layers,
        args.num_heads, args.encode_pos, args.max_pos, args.drop_prob
    ).to(device)

    model_pkl = os.path.join(ckpt_dir, "model.pkl")
    model_pt = os.path.join(ckpt_dir, "model.pt")
    ckpt_path = model_pkl if os.path.exists(model_pkl) else model_pt
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    preds_list, trues_list, dts_list = [], [], []
    with torch.no_grad():
        for batch in test_batches:
            item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t, labels = _unpack_batch(batch)
            dt_arg = delta_t.to(device) if (use_forgetting and delta_t is not None) else None
            out = model(
                item_in.to(device), skill_in.to(device), label_in.to(device),
                d_cnt.to(device), d_cor.to(device), d_sc.to(device), delta_t=dt_arg
            )
            mask = labels >= 0
            preds_list.append(torch.sigmoid(out[0][mask]).flatten().cpu().numpy())
            trues_list.append(labels[mask].flatten().cpu().numpy())
            if delta_t is not None:
                dts_list.append(delta_t[mask].flatten().cpu().numpy())

    y_pred = np.concatenate(preds_list)
    y_true = np.concatenate(trues_list)
    dts = np.concatenate(dts_list) if dts_list else None
    lam = F.softplus(model.forget_gate.decay_rate.weight[1:]).detach().cpu().numpy().flatten()
    return y_true, y_pred, dts, lam


def main():
    save_root = _cli_args.save_root
    out_dir = _cli_args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    configs = [
        ("algebra05", "alg05_base", "alg05_fg_init3", 32),
        ("nips34", "nips34_base", "nips34_fg_init3", 16),
    ]

    available = []
    for ds, base_name, fg_name, bs in configs:
        base_dir = os.path.join(save_root, base_name)
        fg_dir = os.path.join(save_root, fg_name)
        if os.path.exists(base_dir) and os.path.exists(fg_dir):
            available.append((ds, base_dir, fg_dir, bs))
        else:
            print(f"[Skip] Missing checkpoint folder for {ds}: {base_dir} or {fg_dir}")

    if not available:
        raise FileNotFoundError(f"No matching checkpoint folders found under {save_root}")

    results = {}
    metrics_rows = []
    for ds, base_dir, fg_dir, bs in available:
        print(f"Evaluating {ds}...")
        yt_b, yp_b, dts_b, _ = load_and_eval(ds, base_dir, False, bs)
        yt_f, yp_f, dts_f, lam_f = load_and_eval(ds, fg_dir, True, bs)
        results[ds] = {
            "yt_b": yt_b, "yp_b": yp_b, "dts_b": dts_b,
            "yt_f": yt_f, "yp_f": yp_f, "dts_f": dts_f, "lam": lam_f,
        }
        for label, yt, yp, dts in [("Base DDKC", yt_b, yp_b, dts_b), ("DDKC-TFG", yt_f, yp_f, dts_f)]:
            ece_all, _, _, _ = compute_ece(yt, yp)
            brier_all = brier_score_loss(yt, yp)
            long_mask = dts > 24.0
            ece_long, _, _, _ = compute_ece(yt[long_mask], yp[long_mask])
            brier_long = brier_score_loss(yt[long_mask], yp[long_mask])
            metrics_rows.append({
                "Dataset": ds,
                "Model": label,
                "AUC": round(roc_auc_score(yt, yp), 5),
                "ACC": round(accuracy_score(yt, yp.round()), 5),
                "ECE_All": round(ece_all, 5),
                "Brier_All": round(brier_all, 5),
                "ECE_gt24h": round(ece_long, 5),
                "Brier_gt24h": round(brier_long, 5),
            })

    df_metrics = pd.DataFrame(metrics_rows)
    df_metrics.to_csv(os.path.join(out_dir, "calibration_metrics.csv"), index=False)
    print("\n=== Calibration & Performance Summary ===")
    print(df_metrics.to_string(index=False))

    # Figure 1: Learned lambda_c distributions
    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 4.2), dpi=300)
    if n == 1:
        axes = [axes]
    for ax, (ds, _, _, _) in zip(axes, available):
        lam = results[ds]["lam"]
        ax.hist(lam, bins=20, color="#2B5B84", alpha=0.82, edgecolor="white")
        ax.axvline(lam.mean(), color="#D9534F", linestyle="--", linewidth=1.8, label=f"Mean = {lam.mean():.4f}")
        ax.axvline(lam.min(), color="#5CB85C", linestyle=":", linewidth=1.5, label=f"Min = {lam.min():.4f}")
        ax.axvline(lam.max(), color="#F0AD4E", linestyle=":", linewidth=1.5, label=f"Max = {lam.max():.4f}")
        ax.set_title(f"{ds}: Concept-Adaptive Forgetting Rate ($\\lambda_c$)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Learned Decay Rate $\\lambda_c$", fontsize=10)
        ax.set_ylabel("Number of Concepts", fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig1_path = os.path.join(out_dir, "fig1_lambda_distribution.png")
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 2: Retention factor curves f(dt) = exp(-lambda * ln(1 + dt))
    dt_grid = np.linspace(0, 168, 400)
    tau = np.log1p(dt_grid)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 4.2), dpi=300)
    if n == 1:
        axes = [axes]
    for ax, (ds, _, _, _) in zip(axes, available):
        lam = results[ds]["lam"]
        ax.plot(dt_grid, np.exp(-lam.min() * tau), color="#5CB85C", linewidth=2.0, label=f"Slowest ($\\lambda_{{min}}={lam.min():.4f}$)")
        ax.plot(dt_grid, np.exp(-lam.mean() * tau), color="#2B5B84", linewidth=2.2, label=f"Mean ($\\lambda_{{mean}}={lam.mean():.4f}$)")
        ax.plot(dt_grid, np.exp(-lam.max() * tau), color="#D9534F", linewidth=2.0, label=f"Fastest ($\\lambda_{{max}}={lam.max():.4f}$)")
        ax.axvline(24.0, color="gray", linestyle="--", linewidth=1.2, alpha=0.7, label="24h Threshold")
        ax.set_title(f"{ds}: Retention Factor $f(\\Delta t)$ Over 7 Days", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time Interval $\\Delta t$ (hours)", fontsize=10)
        ax.set_ylabel("Retention Factor $f(\\Delta t)$", fontsize=10)
        ax.set_ylim(0.65, 1.01)
        ax.legend(frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig2_path = os.path.join(out_dir, "fig2_retention_curves.png")
    plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 3: Reliability Diagram (Calibration Comparison)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 4.4), dpi=300)
    if n == 1:
        axes = [axes]
    for ax, (ds, _, _, _) in zip(axes, available):
        r = results[ds]
        ece_b, conf_b, acc_b, _ = compute_ece(r["yt_b"], r["yp_b"])
        ece_f, conf_f, acc_f, _ = compute_ece(r["yt_f"], r["yp_f"])
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6, label="Perfect Calibration")
        valid_b = ~np.isnan(acc_b)
        valid_f = ~np.isnan(acc_f)
        ax.plot(conf_b[valid_b], acc_b[valid_b], "o-", color="#7F8C8D", linewidth=1.8, markersize=5, label=f"Base DDKC (ECE={ece_b:.4f})")
        ax.plot(conf_f[valid_f], acc_f[valid_f], "s-", color="#2B5B84", linewidth=2.0, markersize=5, label=f"DDKC-TFG (ECE={ece_f:.4f})")
        ax.set_title(f"{ds}: Reliability Diagram (10 Bins)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability", fontsize=10)
        ax.set_ylabel("Fraction of Positives", fontsize=10)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig3_path = os.path.join(out_dir, "fig3_calibration_comparison.png")
    plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nSaved all figures and CSV to: {out_dir}")


if __name__ == "__main__":
    main()
