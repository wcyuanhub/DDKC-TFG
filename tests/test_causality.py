# -*- coding: utf-8 -*-
"""Automated causality, batch-independence, zero-leakage, and TFG verification tests."""
import os
import sys
import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_process_causal import add_difficulty_features
from models.model_ddkc_causal import CausalDDKC, CausalTimeForgettingGate


def _make_synthetic_batch(bsz=4, seq_len=25, num_items=50, num_skills=12, seed=0):
    rng = np.random.RandomState(seed)
    item = torch.from_numpy(rng.randint(1, num_items + 1, size=(bsz, seq_len))).long()
    skill = torch.from_numpy(rng.randint(1, num_skills + 1, size=(bsz, seq_len))).long()
    prev_item = torch.cat([torch.zeros(bsz, 1, dtype=torch.long), item[:, :-1]], dim=1)
    prev_skill = torch.cat([torch.zeros(bsz, 1, dtype=torch.long), skill[:, :-1]], dim=1)
    resp = torch.from_numpy(rng.randint(0, 2, size=(bsz, seq_len))).long()
    prev_resp = torch.cat([torch.zeros(bsz, 1, dtype=torch.long), resp[:, :-1] + 1], dim=1)
    d = torch.from_numpy(rng.uniform(0.0, 1.0, size=(bsz, seq_len, 3))).float()
    prev_d = torch.cat([torch.zeros(bsz, 1, 3), d[:, :-1, :]], dim=1)
    dt_prev = torch.from_numpy(rng.exponential(10.0, size=(bsz, seq_len))).float()
    dt_prev[:, 0] = 0.0
    dt_skill = torch.from_numpy(rng.exponential(20.0, size=(bsz, seq_len))).float()
    dt_skill[:, 0] = 0.0
    rep_skill = torch.arange(seq_len).unsqueeze(0).expand(bsz, -1).float()
    return {
        "item": item,
        "skill": skill,
        "prev_item": prev_item,
        "prev_skill": prev_skill,
        "prev_resp": prev_resp,
        "d": d,
        "prev_d": prev_d,
        "dt_prev": dt_prev,
        "dt_skill": dt_skill,
        "rep_skill": rep_skill,
        "label": resp,
    }


class TestCausalityAndLeakage(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.num_items = 50
        self.num_skills = 12
        self.model = CausalDDKC(
            num_items=self.num_items,
            num_skills=self.num_skills,
            embed_size=64,
            hidden_dim=64,
            num_heads=4,
            drop_prob=0.1,
            use_forgetting=True,
            forgetting_init=-2.0,
            forgetting_mode="adaptive",
            interval_mode="eff",
        )
        self.model.eval()

    def test_strict_temporal_causality(self):
        batch = _make_synthetic_batch(bsz=4, seq_len=25, num_items=self.num_items, num_skills=self.num_skills, seed=1)
        cutoff = 10
        with torch.no_grad():
            orig_logits = self.model(batch)["logits"].clone()

        mutated = {k: v.clone() for k, v in batch.items()}
        rng = np.random.RandomState(99)
        tail = 25 - (cutoff + 1)
        mutated["item"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_items + 1, size=(4, tail))).long()
        mutated["skill"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_skills + 1, size=(4, tail))).long()
        mutated["prev_item"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_items + 1, size=(4, tail))).long()
        mutated["prev_skill"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_skills + 1, size=(4, tail))).long()
        mutated["prev_resp"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, 3, size=(4, tail))).long()
        mutated["d"][:, cutoff + 1 :, :] = torch.rand(4, tail, 3)
        mutated["prev_d"][:, cutoff + 1 :, :] = torch.rand(4, tail, 3)
        mutated["dt_prev"][:, cutoff + 1 :] = torch.rand(4, tail) * 100.0
        mutated["dt_skill"][:, cutoff + 1 :] = torch.rand(4, tail) * 200.0
        mutated["rep_skill"][:, cutoff + 1 :] = torch.rand(4, tail) * 10.0

        with torch.no_grad():
            new_logits = self.model(mutated)["logits"]

        max_diff = (orig_logits[:, : cutoff + 1] - new_logits[:, : cutoff + 1]).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Future tokens leaked into steps <= {cutoff}: max_diff={max_diff}")

    def test_strict_batch_independence(self):
        batch4 = _make_synthetic_batch(bsz=4, seq_len=30, num_items=self.num_items, num_skills=self.num_skills, seed=2)
        # Pad sequence 0 after index 18
        for k, v in batch4.items():
            if k == "label":
                batch4[k][0, 18:] = -1
            else:
                batch4[k][0, 18:] = 0

        single = {k: v[:1, :18].clone() for k, v in batch4.items()}
        with torch.no_grad():
            out_single = self.model(single)["logits"][0, :18]
            out_batch = self.model(batch4)["logits"][0, :18]

        max_diff = (out_single - out_batch).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Batch cross-contamination detected: max_diff={max_diff}")

    def test_zero_label_leakage_in_difficulty_stats(self):
        rng = np.random.RandomState(7)
        rows = []
        for uid in range(30):
            n_steps = 20
            for t in range(n_steps):
                rows.append({
                    "user_id": uid,
                    "item_id": int(rng.randint(0, 25)),
                    "skill_id": int(rng.randint(0, 6)),
                    "timestamp": float(t * 3600),
                    "correct": int(rng.randint(0, 2)),
                })
        df = pd.DataFrame(rows)
        train_df = df[df["user_id"] < 20].copy()
        test_df = df[df["user_id"] >= 20].copy()

        # 1) Flipping test labels must leave test features bit-identical
        test_flipped = test_df.copy()
        test_flipped["correct"] = 1 - test_flipped["correct"]
        _, (feat_orig,) = add_difficulty_features(train_df, [test_df], n_folds=5, smoothing=5.0, seed=0)
        _, (feat_flip,) = add_difficulty_features(train_df, [test_flipped], n_folds=5, smoothing=5.0, seed=0)
        self.assertEqual(float(np.max(np.abs(feat_orig - feat_flip))), 0.0)

        # 2) Flipping one training student's labels must leave that student's own OOF features unchanged
        target_uid = 3
        train_flipped = train_df.copy()
        mask_u = train_flipped["user_id"] == target_uid
        train_flipped.loc[mask_u, "correct"] = 1 - train_flipped.loc[mask_u, "correct"]

        tr_orig, _ = add_difficulty_features(train_df, [test_df], n_folds=5, smoothing=5.0, seed=0)
        tr_flip, _ = add_difficulty_features(train_flipped, [test_df], n_folds=5, smoothing=5.0, seed=0)
        u_pos = (train_df["user_id"] == target_uid).values
        self.assertEqual(float(np.max(np.abs(tr_orig[u_pos] - tr_flip[u_pos]))), 0.0)

    def test_tfg_behavior_and_gradients(self):
        gate = CausalTimeForgettingGate(num_skills=10, hidden_dim=16, init_val=-2.0, mode="adaptive")
        gate.eval()
        h = torch.randn(2, 5, 16)
        skills = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 1]], dtype=torch.long)

        # At delta_t == 0, gate must return h identically
        dt_zero = torch.zeros(2, 5)
        h_zero = gate(h, skills, dt_zero)
        self.assertLess((h_zero - h).abs().max().item(), 1e-6)

        # Retention factor decreases strictly as delta_t increases
        tau_1 = torch.log1p(torch.tensor(1.0))
        tau_2 = torch.log1p(torch.tensor(48.0))
        lam = F.softplus(gate.decay_rate(skills[0, 0]))
        f_1 = torch.exp(-lam * tau_1).item()
        f_2 = torch.exp(-lam * tau_2).item()
        self.assertGreater(f_1, f_2)

        # Gradient flow through full CausalDDKC
        self.model.train()
        batch = _make_synthetic_batch(bsz=4, seq_len=20, num_items=self.num_items, num_skills=self.num_skills, seed=5)
        out = self.model(batch)
        loss = F.binary_cross_entropy_with_logits(out["logits"], batch["label"].float())
        loss.backward()

        self.assertIsNotNone(self.model.forget_gate.decay_rate.weight.grad)
        self.assertGreater(self.model.forget_gate.decay_rate.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(self.model.kan.layers[0].spline_weight.grad)
        self.assertGreater(self.model.kan.layers[0].spline_weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(self.model.resp_embeds.weight.grad)
        self.assertGreater(self.model.resp_embeds.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
