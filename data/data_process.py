# -*- coding: utf-8 -*-
"""
@CreateTime :       2024/05/28 21:25
@File       :       data_process.py
@Software   :       PyCharm
@Framework  :       Pytorch
@LastModify :       2026/12/03
"""

import os
import torch
from random import shuffle
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from utils.config import *


def get_problemDefine(df, max_length, save_dir=None):
    input_df = df.copy()
    all_answer_count = len(input_df)

    item_stats = input_df.groupby("item_id")["correct"].agg(["count", "mean"])
    d_count_map = (2.0 * item_stats["count"] / all_answer_count).to_dict()
    d_correct_map = item_stats["mean"].to_dict()

    skill_stats = input_df.groupby("skill_id")["correct"].mean().to_dict()

    input_df["d_count"] = input_df["item_id"].map(d_count_map).astype(float)
    input_df["d_correct"] = input_df["item_id"].map(d_correct_map).astype(float)
    input_df["d_skill_correct"] = input_df["skill_id"].map(skill_stats).astype(float)

    print("Finished List_out")
    for col in ("d_count", "d_correct", "d_skill_correct"):
        col_max = input_df[col].max()
        col_min = input_df[col].min()
        denom = col_max - col_min
        if denom > 0:
            input_df[col] = (input_df[col] - col_min) / denom
        else:
            input_df[col] = 0.0

    return input_df


def get_data(df, max_length, train_split=0.8, randomize=True):
    """Extract sequences from dataframe.

    Arguments:
        df (pandas Dataframe): output by prepare_data.py / data_level_out
        max_length (int): maximum length of a sequence chunk
        train_split (float): proportion of data to use for training
    """
    has_ts = "timestamp" in df.columns

    item_ids, skill_ids, labels = [], [], []
    d_count, d_correct, d_skill_correct, delta_ts = [], [], [], []

    for _, u_df in df.groupby("user_id", sort=False):
        item_ids.append(torch.tensor(u_df["item_id"].values, dtype=torch.long))
        skill_ids.append(torch.tensor(u_df["skill_id"].values, dtype=torch.long))
        labels.append(torch.tensor(u_df["correct"].values, dtype=torch.long))
        d_count.append(torch.tensor(u_df["d_count"].values, dtype=torch.float32))
        d_correct.append(torch.tensor(u_df["d_correct"].values, dtype=torch.float32))
        d_skill_correct.append(torch.tensor(u_df["d_skill_correct"].values, dtype=torch.float32))

        if has_ts:
            ts = torch.tensor(u_df["timestamp"].values, dtype=torch.float32)
            dt = torch.zeros_like(ts)
            if len(ts) > 1:
                dt[1:] = torch.clamp(ts[1:] - ts[:-1], min=0.0) / 3600.0
            delta_ts.append(dt)

    item_inputs = [torch.cat((torch.zeros(1, dtype=torch.long), i + 1))[:-1] for i in item_ids]
    skill_inputs = [torch.cat((torch.zeros(1, dtype=torch.long), s + 1))[:-1] for s in skill_ids]
    label_inputs = [torch.cat((torch.zeros(1, dtype=torch.long), l))[:-1] for l in labels]

    def chunk(seq_list):
        if seq_list[0] is None:
            return seq_list
        split_list = [torch.split(elem, max_length) for elem in seq_list]
        return [elem for sublist in split_list for elem in sublist]

    if has_ts:
        lists = (item_inputs, skill_inputs, label_inputs, labels, d_count, d_correct, d_skill_correct, delta_ts)
    else:
        lists = (item_inputs, skill_inputs, label_inputs, labels, d_count, d_correct, d_skill_correct)

    chunked_lists = [chunk(l) for l in lists]
    data = list(zip(*chunked_lists))
    if randomize:
        shuffle(data)

    train_size = int(train_split * len(data))
    train_data, val_data = data[:train_size], data[train_size:]
    return train_data, val_data


def prepare_batches(data, batch_size, randomize=True):
    """Prepare batches grouping padded sequences.

    Arguments:
        data (list of tuples of torch Tensor): output by get_data
        batch_size (int): number of sequences per batch
    Output:
        batches (list of lists of torch Tensor)
    """
    if randomize:
        shuffle(data)
    batches = []
    for k in range(0, len(data), batch_size):
        batch = data[k:k + batch_size]
        seq_lists = list(zip(*batch))
        inputs_and_ids = [
            pad_sequence(seqs, batch_first=True, padding_value=0)
            if (seqs[0] is not None) else None
            for seqs in seq_lists[:]
        ]
        del inputs_and_ids[3]
        labels = pad_sequence(seq_lists[3], batch_first=True, padding_value=-1)
        batches.append([*inputs_and_ids, labels])

    return batches


def data_level_out(input_df, mode):
    data_defines = get_problemDefine(input_df, args.max_length, args.dataset)
    data_sorted_defines = data_defines.sort_index(ascending=True)
    data_path = os.path.join("data", args.dataset)
    os.makedirs(data_path, exist_ok=True)

    if mode == "train":
        data_sorted_defines.to_csv(os.path.join(data_path, "prelevel_data_train.csv"), sep="\t", index=False)
        data_sorted_defines.to_csv(os.path.join(data_path, "prelevel_data_train.txt"), sep="\t", index=False)
    elif mode == "test":
        data_sorted_defines.to_csv(os.path.join(data_path, "prelevel_data_test.csv"), sep="\t", index=False)
        data_sorted_defines.to_csv(os.path.join(data_path, "prelevel_data_test.txt"), sep="\t", index=False)
    else:
        print("Please enter mode")

    return data_sorted_defines


def format_list2str(input_list):
    return [str(x) for x in input_list]


def get_user_inters(df):
    """convert df to user sequences"""
    user_inters = []
    for user, group in df.groupby("UserId", sort=False):
        group = group.sort_values(["answer_timestamp", "tmp_index"], ascending=True)

        seq_skills = group['SubjectId_level3_str'].tolist()
        seq_ans = group['IsCorrect'].tolist()
        seq_response_cost = ["NA"]
        seq_start_time = group['answer_timestamp'].tolist()
        seq_problems = group['QuestionId'].tolist()
        seq_len = len(group)
        user_inters.append(
            [[str(user), str(seq_len)],
             format_list2str(seq_problems),
             format_list2str(seq_skills),
             format_list2str(seq_ans),
             format_list2str(seq_start_time),
             format_list2str(seq_response_cost)])
    return user_inters
