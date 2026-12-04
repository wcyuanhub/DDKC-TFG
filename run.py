# -*- coding: utf-8 -*-
"""
@CreateTime :       2024/05/30 21:25
@File       :       run.py
@Software   :       PyCharm
@Framework  :       Pytorch
@LastModify :       2026/12/03
"""

import os
import random
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, mean_absolute_error, mean_squared_error
from torch.optim import Adam
from tqdm import tqdm

from data.data_process import get_data, prepare_batches, data_level_out
from models.model_ddkc import DDKC
from train_ddkc import Logger, Saver, trains, _unpack_batch
from utils.config import *


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(train_data, val_data, test_data, test_df, model, optimizer):
    logger = None
    while True:
        try:
            param_str = (
                f'{args.dataset},'
                f'batch_size={args.batch_size},'
                f'max_length={args.max_length},'
                f'encode_pos={args.encode_pos},'
                f'max_pos={args.max_pos},'
                f'fg={args.use_forgetting}'
            )
            logger = Logger(os.path.join(args.logdir, param_str))
            saver = Saver(args.savedir, param_str)
            if args.model_name == "ddkc":
                trains(train_data, val_data, test_data, model, optimizer, saver, args.num_epochs, args.batch_size, args.grad_clip)
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and args.batch_size > 1:
                args.batch_size = args.batch_size // 2
                print(f'Batch does not fit on gpu, reducing size to {args.batch_size}')
            else:
                raise
    if logger is not None:
        logger.close()


def run_evaluation(model, test_batches, test_df):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fg = str(args.use_forgetting).lower() == "true"

    test_preds = []
    test_trues = []
    test_dts = []
    mean_y = []

    model.eval()
    its = tqdm(test_batches, ncols=100)
    for batch in its:
        item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t, labels = _unpack_batch(batch)
        item_in = item_in.to(device)
        skill_in = skill_in.to(device)
        label_in = label_in.to(device)
        d_cnt = d_cnt.to(device)
        d_cor = d_cor.to(device)
        d_sc = d_sc.to(device)
        dt_arg = delta_t.to(device) if (use_fg and delta_t is not None) else None

        with torch.no_grad():
            out = model(item_in, skill_in, label_in, d_cnt, d_cor, d_sc, delta_t=dt_arg)
            preds = out[0]
            difficulty = out[4]
            mask = labels >= 0
            test_preds.append(torch.sigmoid(preds[mask]).flatten().cpu().numpy())
            test_trues.append(labels[mask].flatten().cpu().numpy())
            if delta_t is not None:
                test_dts.append(delta_t[mask].flatten().cpu().numpy())
            mean_y.append(difficulty)

    print("Avg. Comprehensive Difficulty:", sum(mean_y) / len(mean_y))
    y_pred = np.concatenate(test_preds)
    y_true = np.concatenate(test_trues)
    print("auc_test = ", roc_auc_score(y_true, y_pred))

    if test_dts:
        dts = np.concatenate(test_dts)
        short_mask = dts <= 24.0
        long_mask = dts > 24.0
        if short_mask.sum() > 0 and len(np.unique(y_true[short_mask])) > 1:
            print(
                f"Stratum <=24h (n={short_mask.sum()}): "
                f"AUC={roc_auc_score(y_true[short_mask], y_pred[short_mask]):.4f}, "
                f"ACC={accuracy_score(y_true[short_mask], y_pred[short_mask].round()):.4f}"
            )
        if long_mask.sum() > 0 and len(np.unique(y_true[long_mask])) > 1:
            print(
                f"Stratum >24h  (n={long_mask.sum()}): "
                f"AUC={roc_auc_score(y_true[long_mask], y_pred[long_mask]):.4f}, "
                f"ACC={accuracy_score(y_true[long_mask], y_pred[long_mask].round()):.4f}"
            )

    if use_fg and hasattr(model, "forget_gate"):
        if getattr(model.forget_gate, "mode", "adaptive") == "global":
            lam_g = F.softplus(model.forget_gate.global_decay).item()
            print(f"Learned global lambda: {lam_g:.4f}")
        else:
            lam = F.softplus(model.forget_gate.decay_rate.weight[1:]).detach().cpu()
            print(f"Learned lambda_c (min/mean/max): {lam.min():.4f} / {lam.mean():.4f} / {lam.max():.4f}")

    return y_true, y_pred


if __name__ == "__main__":
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_df = pd.read_csv(os.path.join('data', args.dataset, 'preprocessed_data.csv'), sep="\t")
    os.makedirs(args.savedir, exist_ok=True)

    if args.model_name == "ddkc":
        pkl_path = os.path.join(args.savedir, 'dataset.pkl')
        if not os.path.exists(pkl_path):
            prelevel_test = os.path.join('data', args.dataset, 'prelevel_data_test.csv')
            if not os.path.exists(prelevel_test):
                print("Prelevel data is not exist, begin to preprocess test data.")
                test_df = pd.read_csv(os.path.join('data', args.dataset, 'preprocessed_data_test.csv'), sep="\t")
                test_df = data_level_out(test_df, mode="test")
            else:
                test_df = pd.read_csv(prelevel_test, sep="\t")
            torch.save(test_df, pkl_path)
        else:
            test_df = torch.load(pkl_path, weights_only=False)
        test_data, _ = get_data(test_df, args.max_length, train_split=1.0, randomize=False)

    num_items = int(full_df["item_id"].max() + 1)
    num_skills = int(full_df["skill_id"].max() + 1)
    if args.model_name == "ddkc":
        model = DDKC(
            num_items, num_skills, args.embed_size, args.num_attn_layers,
            args.num_heads, args.encode_pos, args.max_pos, args.drop_prob
        ).to(device)
    else:
        raise ValueError("Please enter model_name='ddkc' for training and evaluation")

    if args.eval != "True":
        print(args)
        prelevel_train = os.path.join('data', args.dataset, 'prelevel_data_train.csv')
        if not os.path.exists(prelevel_train):
            print("Prelevel data is not exist, begin to preprocess train data.")
            train_df = pd.read_csv(os.path.join('data', args.dataset, 'preprocessed_data_train.csv'), sep="\t")
            train_df = data_level_out(train_df, mode="train")
        else:
            train_df = pd.read_csv(prelevel_train, sep="\t")
        train_data, val_data = get_data(train_df, args.max_length)
        optimizer = Adam(model.parameters(), lr=args.lr)
        try:
            run_training(train_data, val_data, test_data, test_df, model, optimizer)
        except KeyboardInterrupt:
            print("Exiting from training early.")

    print("Begin Evaluation: ")
    model_pkl = os.path.join(args.savedir, "model.pkl")
    model_pt = os.path.join(args.savedir, "model.pt")
    ckpt_path = model_pkl if os.path.exists(model_pkl) else model_pt
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    has_fg_keys = any(k.startswith("forget_gate.") for k in state_dict.keys())
    incompat = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {"forget_gate.global_decay"} if has_fg_keys else None
    if has_fg_keys:
        bad_missing = [k for k in incompat.missing_keys if k not in allowed_missing]
    else:
        bad_missing = [k for k in incompat.missing_keys if not k.startswith("forget_gate.")]
    if bad_missing or incompat.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing}, unexpected={incompat.unexpected_keys}")

    test_batches = prepare_batches(test_data, args.batch_size, randomize=False)
    y_true, y_pred = run_evaluation(model, test_batches, test_df)

    print('\nAccepted test performance in ' + str(args.dataset) + " :")
    print("AUC:", roc_auc_score(y_true, y_pred))
    print("ACC:", accuracy_score(y_true, np.asarray(y_pred).round()))
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", mean_squared_error(y_true, y_pred) ** 0.5)
