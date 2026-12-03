import numpy as np
import pandas as pd
from scipy import sparse
import argparse
import os


def _resolve_raw_file(data_path, data_name, filenames):
    for fname in filenames:
        p1 = os.path.join(data_path, fname)
        if os.path.exists(p1):
            return p1
        p2 = os.path.join("..", "data", data_name, fname)
        if os.path.exists(p2):
            return p2
    raise FileNotFoundError(
        f"Could not find any of {filenames} in {data_path} or {os.path.join('..', 'data', data_name)}"
    )


def prepare_assistments(data_name, min_interactions_per_user, remove_nan_skills, train_split=0.8):
    """Preprocess ASSISTments dataset."""
    data_path = os.path.join("data", data_name)
    os.makedirs(data_path, exist_ok=True)
    raw_file = _resolve_raw_file(data_path, data_name, ["data.csv", "preprocessed_data.csv"])
    sep = "\t" if raw_file.endswith("preprocessed_data.csv") else ","
    df = pd.read_csv(raw_file, sep=sep, encoding="ISO-8859-1", low_memory=False)

    if data_name == "assistments09":
        if "problem_id" in df.columns:
            df = df.rename(columns={"problem_id": "item_id"})
        df["timestamp"] = np.zeros(len(df), dtype=np.int64)
    elif data_name == "assistments12":
        if "problem_id" in df.columns:
            df = df.rename(columns={"problem_id": "item_id"})
        df["timestamp"] = pd.to_datetime(df["start_time"])
        df["timestamp"] = df["timestamp"] - df["timestamp"].min()
        df["timestamp"] = df["timestamp"].apply(lambda x: x.total_seconds()).astype(np.int64)
    elif data_name == "assistments15":
        if "sequence_id" in df.columns:
            df = df.rename(columns={"sequence_id": "item_id"})
        df["skill_id"] = df["item_id"]
        df["timestamp"] = np.zeros(len(df), dtype=np.int64)
    elif data_name == "assistments17":
        df = df.rename(columns={
            "startTime": "timestamp",
            "studentId": "user_id",
            "problemId": "item_id",
            "skill": "skill_id",
        })
        df["timestamp"] = df["timestamp"] - df["timestamp"].min()

    # Remove continuous outcomes
    df = df[df["correct"].isin([0, 1])].copy()
    df["correct"] = df["correct"].astype(np.int32)

    # Filter nan skills
    if remove_nan_skills:
        df = df[~df["skill_id"].isnull()].copy()
    else:
        df.loc[df["skill_id"].isnull(), "skill_id"] = -1

    # Filter too short sequences
    df = df.groupby("user_id").filter(lambda x: len(x) >= min_interactions_per_user).copy()

    df["user_id"] = np.unique(df["user_id"], return_inverse=True)[1]
    df["item_id"] = np.unique(df["item_id"], return_inverse=True)[1]
    df["skill_id"] = np.unique(df["skill_id"], return_inverse=True)[1]

    # Build Q-matrix
    Q_mat = np.zeros((len(df["item_id"].unique()), len(df["skill_id"].unique())))
    for item_id, skill_id in df[["item_id", "skill_id"]].values:
        Q_mat[item_id, skill_id] = 1

    # Remove row duplicates due to multiple skills for one item
    if data_name == "assistments09" and "order_id" in df.columns:
        df = df.drop_duplicates("order_id")
    elif data_name == "assistments17":
        df = df.drop_duplicates(["user_id", "timestamp"])

    # Get unique skill id from combination of all skill ids
    unique_skill_ids = np.unique(Q_mat, axis=0, return_inverse=True)[1]
    df["skill_id"] = unique_skill_ids[df["item_id"]]

    # Sort data temporally
    if data_name in ["assistments12", "assistments17"]:
        df.sort_values(by="timestamp", inplace=True)
    elif data_name == "assistments09" and "order_id" in df.columns:
        df.sort_values(by="order_id", inplace=True)
    elif data_name == "assistments15" and "log_id" in df.columns:
        df.sort_values(by="log_id", inplace=True)

    # Sort data by users, preserving temporal order for each user
    df = pd.concat([u_df for _, u_df in df.groupby("user_id")])

    df = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]
    df.reset_index(inplace=True, drop=True)

    bkt_dataset = df[["user_id", "item_id", "correct"]]
    bkt_skills = unique_skill_ids
    bkt_split = np.random.randint(low=0, high=5, size=df["user_id"].nunique()).reshape(1, -1)

    # Train-test split
    users = df["user_id"].unique()
    np.random.shuffle(users)
    split = int(train_split * len(users))
    train_df = df[df["user_id"].isin(users[:split])]
    test_df = df[df["user_id"].isin(users[split:])]

    # Save data
    sparse.save_npz(os.path.join(data_path, "q_mat.npz"), sparse.csr_matrix(Q_mat))
    train_df.to_csv(os.path.join(data_path, "preprocessed_data_train.csv"), sep="\t", index=False)
    test_df.to_csv(os.path.join(data_path, "preprocessed_data_test.csv"), sep="\t", index=False)
    df.to_csv(os.path.join(data_path, "preprocessed_data.csv"), sep="\t", index=False)
    np.savetxt(os.path.join(data_path, "bkt_dataset.txt"), bkt_dataset, fmt='%i')
    np.savetxt(os.path.join(data_path, "bkt_expert_labels.txt"), bkt_skills, fmt='%i')
    np.savetxt(os.path.join(data_path, "bkt_splits.txt"), bkt_split, fmt='%i')
    print(f"Prepared {data_name}: {df['user_id'].nunique()} users, {df['item_id'].nunique()} items, {df['skill_id'].nunique()} skills, {len(df)} interactions.")


def prepare_kddcup10(data_name, min_interactions_per_user, kc_col_name, remove_nan_skills, train_split=0.8):
    """Preprocess KDD Cup 2010 dataset."""
    data_path = os.path.join("data", data_name)
    os.makedirs(data_path, exist_ok=True)
    raw_file = _resolve_raw_file(data_path, data_name, ["data.txt", "preprocessed_data.csv"])
    df = pd.read_csv(raw_file, delimiter='\t', low_memory=False)
    df = df.rename(columns={
        'Anon Student Id': 'user_id',
        'Correct First Attempt': 'correct'
    })

    df["item_id"] = df["Problem Name"] + ":" + df["Step Name"]

    df["timestamp"] = pd.to_datetime(df["First Transaction Time"])
    df["timestamp"] = df["timestamp"] - df["timestamp"].min()
    df["timestamp"] = df["timestamp"].apply(lambda x: x.total_seconds()).astype(np.int64)

    df = df[df["correct"].isin([0, 1])].copy()
    df['correct'] = df['correct'].astype(np.int32)

    if remove_nan_skills:
        df = df[~df[kc_col_name].isnull()].copy()
    else:
        df.loc[df[kc_col_name].isnull(), kc_col_name] = 'NaN'

    df.drop_duplicates(subset=["user_id", "item_id", "timestamp"], inplace=True)
    df = df.groupby("user_id").filter(lambda x: len(x) >= min_interactions_per_user).copy()

    kc_list = []
    for kc_str in df[kc_col_name].unique():
        for kc in str(kc_str).split('~~'):
            kc_list.append(kc)
    kc_set = set(kc_list)
    kc2idx = {kc: i for i, kc in enumerate(kc_set)}

    df["user_id"] = np.unique(df["user_id"], return_inverse=True)[1]
    df["item_id"] = np.unique(df["item_id"], return_inverse=True)[1]

    Q_mat = np.zeros((len(df["item_id"].unique()), len(kc_set)))
    for item_id, kc_str in df[["item_id", kc_col_name]].values:
        for kc in str(kc_str).split('~~'):
            Q_mat[item_id, kc2idx[kc]] = 1

    unique_skill_ids = np.unique(Q_mat, axis=0, return_inverse=True)[1]
    df["skill_id"] = unique_skill_ids[df["item_id"]]

    df.sort_values(by="timestamp", inplace=True)
    df = pd.concat([u_df for _, u_df in df.groupby("user_id")])

    df = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]
    df.reset_index(inplace=True, drop=True)

    bkt_dataset = df[["user_id", "item_id", "correct"]]
    bkt_skills = unique_skill_ids
    bkt_split = np.random.randint(low=0, high=5, size=df["user_id"].nunique()).reshape(1, -1)

    users = df["user_id"].unique()
    np.random.shuffle(users)
    split = int(train_split * len(users))
    train_df = df[df["user_id"].isin(users[:split])]
    test_df = df[df["user_id"].isin(users[split:])]

    sparse.save_npz(os.path.join(data_path, "q_mat.npz"), sparse.csr_matrix(Q_mat))
    train_df.to_csv(os.path.join(data_path, "preprocessed_data_train.csv"), sep="\t", index=False)
    test_df.to_csv(os.path.join(data_path, "preprocessed_data_test.csv"), sep="\t", index=False)
    df.to_csv(os.path.join(data_path, "preprocessed_data.csv"), sep="\t", index=False)
    np.savetxt(os.path.join(data_path, "bkt_dataset.txt"), bkt_dataset, fmt='%i')
    np.savetxt(os.path.join(data_path, "bkt_expert_labels.txt"), bkt_skills, fmt='%i')
    np.savetxt(os.path.join(data_path, "bkt_splits.txt"), bkt_split, fmt='%i')


def _resolve_nips_raw_files(data_path, data_name):
    """Locate raw NIPS2020 Task 3 & 4 files or a pre-merged CSV."""
    search_roots = [
        data_path,
        os.path.join(data_path, "NIPS2020", "public_data"),
        os.path.join("..", "data", data_name),
        os.path.join("..", "data", data_name, "NIPS2020", "public_data"),
    ]

    def _find_first(rel_candidates):
        for root in search_roots:
            for rel in rel_candidates:
                p = os.path.join(root, rel)
                if os.path.exists(p):
                    return p
        return None

    train_file = _find_first(["train_task_3_4.csv", os.path.join("train_data", "train_task_3_4.csv")])
    ans_file = _find_first(["answer_metadata_task_3_4.csv", os.path.join("metadata", "answer_metadata_task_3_4.csv")])
    q_file = _find_first(["question_metadata_task_3_4.csv", os.path.join("metadata", "question_metadata_task_3_4.csv")])
    subj_file = _find_first(["subject_metadata.csv", os.path.join("metadata", "subject_metadata.csv")])

    if all([train_file, ans_file, q_file, subj_file]):
        return "raw_nips2020", (train_file, ans_file, q_file, subj_file)

    premerged = _find_first(["prelevel_data_train.csv", "data.csv"])
    if premerged is not None:
        return "premerged", premerged

    raise FileNotFoundError(
        f"Could not find raw NIPS2020 Task 3 & 4 CSVs or prelevel_data_train.csv in {search_roots}"
    )


def prepare_nips(data_name, min_interactions_per_user=10, remove_nan_skills=True, train_split=0.8):
    import ast

    data_path = os.path.join("data", data_name)
    os.makedirs(data_path, exist_ok=True)
    mode, found = _resolve_nips_raw_files(data_path, data_name)

    if mode == "raw_nips2020":
        train_file, ans_file, q_file, subj_file = found
        train_df = pd.read_csv(train_file, usecols=["QuestionId", "UserId", "AnswerId", "IsCorrect"])
        ans_df = pd.read_csv(ans_file, usecols=["AnswerId", "DateAnswered"])
        q_df = pd.read_csv(q_file, usecols=["QuestionId", "SubjectId"])
        subj_df = pd.read_csv(subj_file, usecols=["SubjectId", "Level"])

        df = train_df.merge(ans_df, on="AnswerId", how="inner")
        df["dt"] = pd.to_datetime(df["DateAnswered"], errors="coerce")
        df = df[df["dt"].notna()].copy()
        df["timestamp"] = (df["dt"] - df["dt"].min()).dt.total_seconds().astype(np.int64)

        df = df.rename(columns={
            "UserId": "user_id",
            "QuestionId": "orig_item_id",
            "IsCorrect": "correct",
        })
        df = df[df["correct"].isin([0, 1])].copy()
        df["correct"] = df["correct"].astype(np.int32)

        level3_subjects = set(subj_df.loc[subj_df["Level"] == 3, "SubjectId"].dropna().astype(int).tolist())
        q_to_skills = {}
        for qid, s_str in zip(q_df["QuestionId"], q_df["SubjectId"]):
            try:
                sids = [int(x) for x in ast.literal_eval(str(s_str))]
            except Exception:
                sids = []
            lvl3 = [sid for sid in sids if sid in level3_subjects]
            if not lvl3 and sids:
                lvl3 = [sids[-1]]
            q_to_skills[int(qid)] = lvl3

        df["skill_list"] = df["orig_item_id"].map(lambda x: q_to_skills.get(int(x), []))
        if remove_nan_skills:
            df = df[df["skill_list"].map(len) > 0].copy()
        else:
            df["skill_list"] = df["skill_list"].map(lambda x: x if len(x) > 0 else [-1])

        df.drop_duplicates(subset=["AnswerId"], inplace=True)
        df = df.groupby("user_id").filter(lambda x: len(x) >= min_interactions_per_user).copy()

        df["user_id"] = np.unique(df["user_id"], return_inverse=True)[1]
        unique_orig_items, inv_items = np.unique(df["orig_item_id"], return_inverse=True)
        df["item_id"] = inv_items

        all_skills = sorted({sid for qid in unique_orig_items for sid in q_to_skills.get(int(qid), [-1])})
        skill2idx = {sid: i for i, sid in enumerate(all_skills)}
        Q_mat = np.zeros((len(unique_orig_items), len(all_skills)))
        for item_idx, orig_qid in enumerate(unique_orig_items):
            sids = q_to_skills.get(int(orig_qid), [])
            if not sids and not remove_nan_skills:
                sids = [-1]
            for sid in sids:
                Q_mat[item_idx, skill2idx[sid]] = 1

        unique_skill_ids = np.unique(Q_mat, axis=0, return_inverse=True)[1]
        df["skill_id"] = unique_skill_ids[df["item_id"]]
    else:
        data = pd.read_csv(found, encoding="ISO-8859-1", low_memory=False)
        df = data.rename(columns={
            "answer_timestamp": "timestamp",
            "UserId": "user_id",
            "QuestionId": "item_id",
            "SubjectId_level3_str": "skill_id",
            "IsCorrect": "correct"
        })
        df["timestamp"] = df["timestamp"] - df["timestamp"].min()
        df = df[df["correct"].isin([0, 1])].copy()
        df["correct"] = df["correct"].astype(np.int32)

        if remove_nan_skills:
            df = df[~df["skill_id"].isnull()].copy()
        else:
            df.loc[df["skill_id"].isnull(), "skill_id"] = -1

        df = df.groupby("user_id").filter(lambda x: len(x) >= min_interactions_per_user).copy()

        df["user_id"] = np.unique(df["user_id"], return_inverse=True)[1]
        df["item_id"] = np.unique(df["item_id"], return_inverse=True)[1]
        df["skill_id"] = np.unique(df["skill_id"], return_inverse=True)[1]

        Q_mat = np.zeros((len(df["item_id"].unique()), len(df["skill_id"].unique())))
        for item_id, skill_id in df[["item_id", "skill_id"]].values:
            Q_mat[item_id, skill_id] = 1

        unique_skill_ids = np.unique(Q_mat, axis=0, return_inverse=True)[1]
        df["skill_id"] = unique_skill_ids[df["item_id"]]

    df.sort_values(by="timestamp", inplace=True)
    df = pd.concat([u_df for _, u_df in df.groupby("user_id")])

    df = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]
    df.reset_index(inplace=True, drop=True)

    users = df["user_id"].unique()
    np.random.shuffle(users)
    split = int(train_split * len(users))
    train_df = df[df["user_id"].isin(users[:split])]
    test_df = df[df["user_id"].isin(users[split:])]

    sparse.save_npz(os.path.join(data_path, "q_mat.npz"), sparse.csr_matrix(Q_mat))
    train_df.to_csv(os.path.join(data_path, "preprocessed_data_train.csv"), sep="\t", index=False)
    test_df.to_csv(os.path.join(data_path, "preprocessed_data_test.csv"), sep="\t", index=False)
    df.to_csv(os.path.join(data_path, "preprocessed_data.csv"), sep="\t", index=False)
    print(f"Prepared {data_name}: {df['user_id'].nunique()} users, {df['item_id'].nunique()} items, {df['skill_id'].nunique()} skills, {len(df)} interactions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Prepare datasets.')
    parser.add_argument('--dataset', type=str, default='assistments09')
    parser.add_argument('--min_interactions', type=int, default=10)
    parser.add_argument('--remove_nan_skills', action='store_true', default=True)
    args = parser.parse_args()

    np.random.seed(42)

    if args.dataset in ["assistments09", "assistments12", "assistments15", "assistments17"]:
        prepare_assistments(
            data_name=args.dataset,
            min_interactions_per_user=args.min_interactions,
            remove_nan_skills=args.remove_nan_skills)
    elif args.dataset == "bridge_algebra06":
        prepare_kddcup10(
            data_name="bridge_algebra06",
            min_interactions_per_user=args.min_interactions,
            kc_col_name="KC(SubSkills)",
            remove_nan_skills=args.remove_nan_skills)
    elif args.dataset == "algebra05":
        prepare_kddcup10(
            data_name="algebra05",
            min_interactions_per_user=args.min_interactions,
            kc_col_name="KC(Default)",
            remove_nan_skills=args.remove_nan_skills)
    elif args.dataset == "nips34":
        prepare_nips(
            data_name=args.dataset,
            min_interactions_per_user=args.min_interactions,
            remove_nan_skills=args.remove_nan_skills)
