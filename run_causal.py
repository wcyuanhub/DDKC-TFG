# -*- coding: utf-8 -*-
"""
Device-agnostic training & evaluation runner for strictly causal DDKC / DDKC-TFG.
Supports CPU, CUDA, and MPS (with macOS <14 allocation check fallback to CPU).
"""
import argparse
import json
import os
import random
import time

import numpy as np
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

from data.data_process_causal import load_dataset, make_batches
from models.model_ddkc_causal import CausalDDKC
from models.modular.stable_learning_causal import learn_sample_weights


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    req = (requested or "auto").lower()
    if req != "auto":
        if req == "mps":
            try:
                if torch.backends.mps.is_available():
                    _ = torch.zeros(1, device="mps")
                    return torch.device("mps")
            except Exception:
                return torch.device("cpu")
            return torch.device("cpu")
        return torch.device(req)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        try:
            _ = torch.zeros(1, device="mps")
            return torch.device("mps")
        except Exception:
            pass
    return torch.device("cpu")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _stratum_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0 or len(np.unique(y_true[mask])) < 2:
        return {"n": n, "AUC": float("nan"), "ACC": float("nan"), "ECE": float("nan"), "Brier": float("nan")}
    yt = y_true[mask]
    yp = y_pred[mask]
    return {
        "n": n,
        "AUC": float(roc_auc_score(yt, yp)),
        "ACC": float(accuracy_score(yt, yp.round())),
        "ECE": float(compute_ece(yt, yp)),
        "Brier": float(brier_score_loss(yt, yp)),
    }


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_model(model: CausalDDKC, batches: list, device: torch.device) -> dict:
    model.eval()
    preds, trues, dt_prevs, dt_skills = [], [], [], []
    for batch in batches:
        b = move_batch(batch, device)
        out = model(b)
        mask = b["label"] >= 0
        preds.append(torch.sigmoid(out["logits"][mask]).cpu().numpy())
        trues.append(b["label"][mask].cpu().numpy())
        dt_prevs.append(b["dt_prev"][mask].cpu().numpy())
        dt_skills.append(b["dt_skill"][mask].cpu().numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    dt_p = np.concatenate(dt_prevs)
    dt_s = np.concatenate(dt_skills)

    res = {
        "n": int(len(y_true)),
        "AUC": float(roc_auc_score(y_true, y_pred)),
        "ACC": float(accuracy_score(y_true, y_pred.round())),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "ECE": float(compute_ece(y_true, y_pred)),
        "Brier": float(brier_score_loss(y_true, y_pred)),
        "le24h": _stratum_metrics(y_true, y_pred, dt_p <= 24.0),
        "gt24h": _stratum_metrics(y_true, y_pred, dt_p > 24.0),
        "skill_gt24h": _stratum_metrics(y_true, y_pred, dt_s > 24.0),
    }

    if model.use_forgetting:
        if model.forget_gate.mode == "global":
            lam_g = float(F.softplus(model.forget_gate.global_decay).item())
            res["lambda_stats"] = {"min": lam_g, "mean": lam_g, "std": 0.0, "median": lam_g, "max": lam_g}
        else:
            lam = F.softplus(model.forget_gate.decay_rate.weight[1:]).detach().cpu().numpy().flatten()
            res["lambda_stats"] = {
                "min": float(lam.min()),
                "mean": float(lam.mean()),
                "std": float(lam.std()),
                "median": float(np.median(lam)),
                "max": float(lam.max()),
            }
    else:
        res["lambda_stats"] = None
    return res


def train_and_evaluate(args) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.savedir, exist_ok=True)

    data_dir = os.path.join("data", args.dataset)
    data, meta = load_dataset(
        data_dir=data_dir,
        max_length=args.max_length,
        val_ratio=0.2,
        seed=args.seed,
        interval=args.interval_mode,
        n_folds=5,
        smoothing=5.0,
        max_users=args.max_users,
    )
    use_fg = str(args.use_forgetting).lower() == "true"
    use_sl = str(args.use_sl).lower() == "true"

    model = CausalDDKC(
        num_items=meta["num_items"],
        num_skills=meta["num_skills"],
        embed_size=args.embed_size,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        drop_prob=args.drop_prob,
        use_forgetting=use_fg,
        forgetting_init=args.forgetting_init,
        forgetting_mode=args.forgetting_mode,
        interval_mode=args.interval_mode,
    ).to(device)

    fg_decay_params, base_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("forget_gate.decay_rate") or name.startswith("forget_gate.global_decay"):
            fg_decay_params.append(param)
        else:
            base_params.append(param)

    optimizer = torch.optim.Adam(
        [
            {"params": base_params, "lr": args.lr, "weight_decay": 0.0},
            {"params": fg_decay_params, "lr": args.fg_lr, "weight_decay": 0.0},
        ]
    )

    val_batches = make_batches(data["val"], args.batch_size, shuffle=False)
    test_batches = make_batches(data["test"], args.batch_size, shuffle=False)
    rng = np.random.RandomState(args.seed)

    pre_features = torch.zeros(args.batch_size, args.hidden_dim, device=device)
    pre_weights = torch.ones(args.batch_size, 1, device=device)

    best_val_auc = -1.0
    best_epoch = 0
    wait = 0
    ckpt_path = os.path.join(args.savedir, "model.pt")
    t_start = time.time()

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        train_batches = make_batches(data["train"], args.batch_size, shuffle=True, rng=rng)
        total_loss = 0.0
        for step_idx, raw_batch in enumerate(train_batches):
            b = move_batch(raw_batch, device)
            mask = b["label"] >= 0
            optimizer.zero_grad()

            w_sl = None
            if use_sl and b["item"].size(0) == args.batch_size:
                with torch.no_grad():
                    cell_det = model(b)["cell_feat"]
                    m_float = mask.unsqueeze(-1).float()
                    c_feat = (cell_det * m_float).sum(dim=1) / m_float.sum(dim=1).clamp(min=1.0)
                w_sl, pre_features, pre_weights = learn_sample_weights(
                    c_feat=c_feat,
                    pre_features=pre_features,
                    pre_weights=pre_weights,
                    steps=args.sl_steps,
                    lr=1.0,
                    num_f=1,
                    lambdap=70.0,
                    decay_pow=2.0,
                    presave_ratio=0.9,
                    global_epoch=epoch - 1,
                    step_idx=step_idx,
                )

            out = model(b, pre_weight=w_sl)
            logits = out["logits"]
            loss_ce = F.binary_cross_entropy_with_logits(logits[mask], b["label"][mask].float())

            if w_sl is not None:
                per_elem = F.binary_cross_entropy_with_logits(
                    logits, torch.clamp(b["label"].float(), min=0.0), reduction="none"
                )
                sample_loss = (per_elem * mask.float()).sum(dim=1) / mask.float().sum(dim=1).clamp(min=1.0)
                loss_sl = (w_sl.squeeze(-1) * sample_loss).mean()
                loss = args.loss_ratio * loss_ce + (1.0 - args.loss_ratio) * loss_sl
            else:
                loss = loss_ce

            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += float(loss.item())

        val_res = evaluate_model(model, val_batches, device)
        is_best = val_res["AUC"] > best_val_auc
        if is_best:
            best_val_auc = val_res["AUC"]
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1

        lam_msg = ""
        if val_res["lambda_stats"] is not None:
            ls = val_res["lambda_stats"]
            lam_msg = f" | lambda(mean/std)={ls['mean']:.4f}/{ls['std']:.4f}"
        print(
            f"[{args.dataset} | fg={use_fg}({args.forgetting_mode}) | sl={use_sl} | s={args.seed}] "
            f"Ep {epoch:02d}/{args.num_epochs:02d} loss={total_loss / max(1, len(train_batches)):.4f} "
            f"Val AUC={val_res['AUC']:.4f} ACC={val_res['ACC']:.4f}{' *' if is_best else ''}{lam_msg}",
            flush=True,
        )
        if wait >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}).", flush=True)
            break

    elapsed = time.time() - t_start
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_res = evaluate_model(model, test_batches, device)
    summary = {
        "dataset": args.dataset,
        "seed": args.seed,
        "device": str(device),
        "use_forgetting": use_fg,
        "forgetting_mode": args.forgetting_mode if use_fg else "none",
        "interval_mode": args.interval_mode,
        "use_sl": use_sl,
        "loss_ratio": args.loss_ratio,
        "forgetting_init": args.forgetting_init,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "elapsed_sec": round(elapsed, 2),
        "meta": meta,
        "test": test_res,
    }
    with open(os.path.join(args.savedir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"==> TEST AUC={test_res['AUC']:.4f} ACC={test_res['ACC']:.4f} RMSE={test_res['RMSE']:.4f} "
        f"ECE={test_res['ECE']:.4f} | >24h AUC={test_res['gt24h']['AUC']:.4f} "
        f"| skill>24h AUC={test_res['skill_gt24h']['AUC']:.4f} | time={elapsed:.1f}s",
        flush=True,
    )
    return summary


def build_parser():
    p = argparse.ArgumentParser(description="Causal & Leakage-Free DDKC-TFG Runner")
    p.add_argument("--dataset", type=str, default="assistments17")
    p.add_argument("--savedir", type=str, default="save_causal/pilot")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=200)
    p.add_argument("--max_users", type=int, default=None)
    p.add_argument("--embed_size", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--drop_prob", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--fg_lr", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--use_forgetting", type=str, default="True")
    p.add_argument("--forgetting_init", type=float, default=-2.0)
    p.add_argument("--forgetting_mode", type=str, default="adaptive", choices=["adaptive", "global", "zero_base"])
    p.add_argument("--interval_mode", type=str, default="eff", choices=["eff", "skill", "prev"])
    p.add_argument("--use_sl", type=str, default="True")
    p.add_argument("--loss_ratio", type=float, default=0.7)
    p.add_argument("--sl_steps", type=int, default=10)
    return p


if __name__ == "__main__":
    train_and_evaluate(build_parser().parse_args())
