# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm

from data.data_process import prepare_batches
from models.modular.stable_learning import weight_learner
from utils.config import args


class Logger:
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = open(os.path.join(log_dir, "train.log"), "a", encoding="utf-8")

    def write(self, msg):
        print(msg)
        self.log_file.write(msg + "\n")
        self.log_file.flush()

    def close(self):
        self.log_file.close()


class Saver:
    def __init__(self, save_dir, param_str):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.best_auc = -1.0

    def save_best(self, model, auc):
        if auc > self.best_auc:
            self.best_auc = auc
            torch.save(model.state_dict(), os.path.join(self.save_dir, "model.pkl"))
            return True
        return False


def _unpack_batch(batch):
    if len(batch) == 8:
        item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t, labels = batch
    else:
        item_in, skill_in, label_in, d_cnt, d_cor, d_sc, labels = batch
        delta_t = None
    return item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t, labels


@torch.no_grad()
def evaluate_val(model, val_batches, use_forgetting=True):
    model.eval()
    preds_all, trues_all = [], []
    for batch in val_batches:
        item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t, labels = _unpack_batch(batch)
        item_in = item_in.cuda()
        skill_in = skill_in.cuda()
        label_in = label_in.cuda()
        d_cnt = d_cnt.cuda()
        d_cor = d_cor.cuda()
        d_sc = d_sc.cuda()
        dt_arg = delta_t.cuda() if (use_forgetting and delta_t is not None) else None
        out = model(item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t=dt_arg)[0]
        mask = labels >= 0
        preds_all.append(torch.sigmoid(out[mask]).flatten().cpu().numpy())
        trues_all.append(labels[mask].flatten().cpu().numpy())
    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(trues_all)
    return roc_auc_score(y_true, y_pred), accuracy_score(y_true, y_pred.round())


def trains(train_data, val_data, test_data, model, optimizer, saver, num_epochs, batch_size, grad_clip):
    use_sl = str(args.if_stableLearning).lower() == "true"
    use_fg = str(args.use_forgetting).lower() == "true"
    alpha = float(args.loss_ratio)

    val_batches = prepare_batches(val_data, batch_size, randomize=False)
    pre_features = torch.zeros(batch_size, 128, 1).cuda()
    pre_weight1 = torch.ones(batch_size, 1).cuda()

    patience = 10
    no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        train_batches = prepare_batches(train_data, batch_size, randomize=True)
        total_loss = 0.0
        pbar = tqdm(enumerate(train_batches), total=len(train_batches), ncols=100, desc=f"Epoch {epoch+1}/{num_epochs}")

        for step, batch in pbar:
            item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t, labels = _unpack_batch(batch)
            item_in = item_in.cuda()
            skill_in = skill_in.cuda()
            label_in = label_in.cuda()
            d_cnt = d_cnt.cuda()
            d_cor = d_cor.cuda()
            d_sc = d_sc.cuda()
            labels = labels.cuda()
            dt_arg = delta_t.cuda() if (use_fg and delta_t is not None) else None

            optimizer.zero_grad()

            if use_sl and item_in.size(0) == batch_size:
                with torch.no_grad():
                    _, c_t_det, _, _, _ = model(
                        item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t=dt_arg
                    )
                    c_feat = c_t_det.mean(dim=1).unsqueeze(-1)  # [batch, 128, 1]
                w_sl, pre_weight1, _ = weight_learner(
                    c_feat, pre_features, pre_weight1, args, global_epoch=epoch, iter=step
                )
                pre_weight1 = pre_weight1.detach()
                pre_features = (pre_features * args.presave_ratio + c_feat.detach() * (1 - args.presave_ratio)).detach()
                w_sl_norm = torch.softmax(w_sl.detach(), dim=0) * item_in.size(0)
                logits = model(
                    item_in, skill_in, label_in, d_cnt, d_cor, d_sc, pre_weight=w_sl_norm, delta_t=dt_arg
                )[0]
            else:
                w_sl_norm = None
                logits = model(
                    item_in, skill_in, label_in, d_cnt, d_cor, d_sc, pre_weight=None, delta_t=dt_arg
                )[0]

            mask = labels >= 0
            logits_flat = logits[mask].squeeze(-1)
            targets_flat = labels[mask].float()
            loss_cr = F.binary_cross_entropy_with_logits(logits_flat, targets_flat)

            if w_sl_norm is not None:
                per_elem = F.binary_cross_entropy_with_logits(
                    logits.squeeze(-1), torch.clamp(labels.float(), min=0.0), reduction="none"
                )
                sample_loss = (per_elem * mask.float()).sum(dim=1) / torch.clamp(mask.float().sum(dim=1), min=1.0)
                loss_sl = (w_sl_norm.squeeze(-1) * sample_loss).mean()
                loss = alpha * loss_cr + (1.0 - alpha) * loss_sl
            else:
                loss = loss_cr

            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{total_loss / (step + 1):.4f}")

        val_auc, val_acc = evaluate_val(model, val_batches, use_forgetting=use_fg)
        is_best = saver.save_best(model, val_auc)
        fg_msg = ""
        if use_fg and hasattr(model, "forget_gate"):
            lam = F.softplus(model.forget_gate.decay_rate.weight[1:]).detach()
            fg_msg = f" | lambda(min/mean/max)={lam.min():.4f}/{lam.mean():.4f}/{lam.max():.4f}"
        print(f"Epoch {epoch+1}: Val AUC={val_auc:.4f}, Val ACC={val_acc:.4f}{' [BEST]' if is_best else ''}{fg_msg}")

        if is_best:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}.")
                break
