# -*- coding: utf-8 -*-
"""Automated causality, batch-independence, zero-leakage, and CM-TFG verification tests."""
import math
import os
import sys
import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_process_causal import add_difficulty_features
from models.model_ddkc_causal import CausalDDKC, CoupledMemoryForgettingGate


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
    time_hr = torch.cumsum(dt_prev, dim=1)
    prev_time_hr = torch.cat([time_hr[:, :1], time_hr[:, :-1]], dim=1)

    dt_skill = torch.zeros(bsz, seq_len, dtype=torch.float32)
    rep_skill = torch.zeros(bsz, seq_len, dtype=torch.float32)
    for b in range(bsz):
        last_t, cnt = {}, {}
        for t in range(seq_len):
            s = int(skill[b, t].item())
            c = cnt.get(s, 0)
            rep_skill[b, t] = float(c)
            cnt[s] = c + 1
            if s in last_t:
                dt_skill[b, t] = float(time_hr[b, t].item() - last_t[s])
            last_t[s] = float(time_hr[b, t].item())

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
        "time_hr": time_hr,
        "prev_time_hr": prev_time_hr,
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
            stability_init=-1.5,
            use_attn_decay=True,
            use_state_decay=True,
            param_scope="concept",
            use_stability=True,
            baseline_mode="dual",
            interval_mode="skill",
        )
        self.model.eval()

    def _build_model(self, **overrides):
        kwargs = dict(
            num_items=self.num_items,
            num_skills=self.num_skills,
            embed_size=64,
            hidden_dim=64,
            num_heads=4,
            drop_prob=0.1,
            use_forgetting=True,
            forgetting_init=-2.0,
            stability_init=-1.5,
            use_attn_decay=True,
            use_state_decay=True,
            param_scope="concept",
            use_stability=True,
            baseline_mode="dual",
            interval_mode="skill",
        )
        kwargs.update(overrides)
        return CausalDDKC(**kwargs)

    def test_strict_temporal_causality_all_modes(self):
        modes = {
            "Full": {},
            "NoAttnDecay": {"use_attn_decay": False},
            "NoStateDecay": {"use_state_decay": False, "use_stability": False},
            "Global": {"param_scope": "global"},
            "ZeroBase": {"baseline_mode": "zero"},
            "NoStability": {"use_stability": False},
            "Base": {"use_forgetting": False},
        }
        batch = _make_synthetic_batch(bsz=4, seq_len=25, num_items=self.num_items, num_skills=self.num_skills, seed=1)
        cutoff = 10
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
        mutated["time_hr"][:, cutoff + 1 :] = mutated["time_hr"][:, cutoff : cutoff + 1] + torch.cumsum(
            mutated["dt_prev"][:, cutoff + 1 :], dim=1
        )
        mutated["prev_time_hr"][:, cutoff + 1 :] = mutated["time_hr"][:, cutoff:-1] + torch.rand(4, tail) * 5.0

        for name, cfg in modes.items():
            torch.manual_seed(123)
            model = self._build_model(**cfg)
            model.eval()
            with torch.no_grad():
                orig_logits = model(batch)["logits"].clone()
                new_logits = model(mutated)["logits"]
            max_diff = (orig_logits[:, : cutoff + 1] - new_logits[:, : cutoff + 1]).abs().max().item()
            self.assertLess(max_diff, 1e-5, f"[{name}] Future tokens leaked into steps <= {cutoff}: max_diff={max_diff}")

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

    def test_sequence_timestamp_alignment(self):
        from data.data_process_causal import SEQ_KEYS, build_sequences, make_batches

        self.assertIn("time_hr", SEQ_KEYS)
        self.assertIn("prev_time_hr", SEQ_KEYS)

        # Student with 6 steps split across 2 chunks of max_length=4, Unix-scale timestamps
        base_ts = 1_700_000_000.0
        offsets_hr = [0.0, 0.5, 2.5, 26.5, 50.5, 51.0]
        df = pd.DataFrame({
            "user_id": [10] * 6,
            "item_id": [0, 1, 2, 3, 4, 5],
            "skill_id": [0, 1, 0, 1, 0, 0],
            "timestamp": [base_ts + h * 3600.0 for h in offsets_hr],
            "correct": [1, 0, 1, 1, 0, 1],
        })
        feats = np.zeros((6, 3), dtype=np.float32)
        seqs = build_sequences(df, feats, max_length=4)
        self.assertEqual(len(seqs), 2)

        # Chunk 0 (steps 0..3)
        c0 = seqs[0]
        self.assertAlmostEqual(float(c0["time_hr"][0]), 0.0, places=5)
        self.assertAlmostEqual(float(c0["prev_time_hr"][0]), 0.0, places=5)
        for t in range(1, 4):
            diff = float(c0["time_hr"][t] - c0["prev_time_hr"][t])
            self.assertAlmostEqual(diff, float(c0["dt_prev"][t]), places=4)
            for j in range(t + 1):
                self.assertGreaterEqual(float(c0["time_hr"][t] - c0["prev_time_hr"][j]), -1e-5)

        # Chunk 1 (steps 4..5): index 0 links back to step 3 (26.5h -> 50.5h => 24.0h gap)
        c1 = seqs[1]
        self.assertAlmostEqual(float(c1["time_hr"][0] - c1["prev_time_hr"][0]), 24.0, places=4)
        self.assertAlmostEqual(float(c1["time_hr"][1] - c1["prev_time_hr"][0]), 24.5, places=4)

        batches = make_batches(seqs, batch_size=2, shuffle=False)
        self.assertEqual(batches[0]["time_hr"].shape, (2, 4))
        self.assertEqual(batches[0]["prev_time_hr"].shape, (2, 4))

    def test_cm_tfg_stage1_attention_bias(self):
        gate_off = CoupledMemoryForgettingGate(num_skills=10, hidden_dim=16, use_attn_decay=False)
        skill = torch.tensor([[1, 2, 1, 0]], dtype=torch.long)
        prev_skill = torch.tensor([[0, 1, 2, 1]], dtype=torch.long)
        time_hr = torch.tensor([[0.0, 2.0, 26.0, 30.0]], dtype=torch.float32)
        prev_time_hr = torch.tensor([[0.0, 0.0, 2.0, 26.0]], dtype=torch.float32)
        self.assertIsNone(gate_off.compute_attn_bias(skill, prev_skill, time_hr, prev_time_hr))

        gate = CoupledMemoryForgettingGate(num_skills=10, hidden_dim=16, forgetting_init=-1.0, use_attn_decay=True)
        with torch.no_grad():
            # Set cross_scale so alpha = softplus(cross_scale) = 2.0 (distinct from 1.0)
            gate.cross_scale.fill_(math.log(math.exp(2.0) - 1.0))

        bias = gate.compute_attn_bias(skill, prev_skill, time_hr, prev_time_hr)
        self.assertEqual(bias.shape, (1, 4, 4))

        # Zero elapsed time -> 0.0 bias (t=0, j=0)
        self.assertAlmostEqual(float(bias[0, 0, 0].item()), 0.0, places=6)

        # Strictly decreases as elapsed time increases for same query t=2 (skill=1):
        # j=1 has prev_skill=1 (same concept, dt=26.0), j=2 has prev_skill=2 (cross concept, dt=24.0)
        lam_1 = float(F.softplus(gate.decay_rate.weight[1]).item())
        alpha = float(F.softplus(gate.cross_scale).item())
        self.assertAlmostEqual(alpha, 2.0, places=5)
        expected_same = -lam_1 * math.log1p(26.0)
        expected_cross = -(alpha * lam_1) * math.log1p(24.0)
        self.assertAlmostEqual(float(bias[0, 2, 1].item()), expected_same, places=5)
        self.assertAlmostEqual(float(bias[0, 2, 2].item()), expected_cross, places=5)
        self.assertLess(float(bias[0, 2, 2].item()), float(bias[0, 2, 1].item()))  # faster cross-concept decay

        # Larger elapsed time on same concept decreases bias further
        time_hr_far = torch.tensor([[0.0, 2.0, 100.0, 110.0]], dtype=torch.float32)
        bias_far = gate.compute_attn_bias(skill, prev_skill, time_hr_far, prev_time_hr)
        self.assertLess(float(bias_far[0, 2, 1].item()), float(bias[0, 2, 1].item()))

        # Padded query (skill == 0 at t=3) must have 0.0 bias everywhere
        self.assertEqual(float(bias[0, 3, :].abs().max().item()), 0.0)

    def test_cm_tfg_stage2_invariants(self):
        torch.manual_seed(7)
        gate = CoupledMemoryForgettingGate(
            num_skills=10,
            hidden_dim=16,
            forgetting_init=-1.0,
            stability_init=-1.0,
            use_attn_decay=True,
            use_state_decay=True,
            param_scope="concept",
            use_stability=True,
            baseline_mode="dual",
        )
        gate.eval()

        y_t = torch.randn(2, 4, 16)
        h_bar = torch.randn(2, 4, 16)
        skill = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long)

        # 1) First-exposure protection: rep_skill == 0 forces f_t == 1.0 and y_tilde == y_t even if dt=100
        dt_large = torch.full((2, 4), 100.0)
        rep_zero = torch.zeros(2, 4)
        y_first, f_first = gate(y_t, h_bar, skill, dt_large, rep_zero)
        self.assertLess((f_first - 1.0).abs().max().item(), 1e-6)
        self.assertLess((y_first - y_t).abs().max().item(), 1e-6)

        # 2) Exact power-law formula check
        dt = torch.tensor([[0.0, 1.0, 24.0, 72.0], [2.0, 12.0, 48.0, 120.0]], dtype=torch.float32)
        rep = torch.tensor([[1.0, 1.0, 3.0, 10.0], [2.0, 5.0, 1.0, 20.0]], dtype=torch.float32)
        _, f_actual = gate(y_t, h_bar, skill, dt, rep)
        lam = F.softplus(gate.decay_rate(skill))
        beta = F.softplus(gate.stability_rate(skill))
        lam_eff = lam / (1.0 + beta * torch.log1p(rep.unsqueeze(-1)))
        f_expected = (1.0 + dt.unsqueeze(-1)).pow(-lam_eff)
        self.assertLess((f_actual - f_expected).abs().max().item(), 1e-6)

        # 3) Repetition consolidation: increasing rep from 1 to 20 at dt=48h strictly increases f_t
        dt_48 = torch.full((2, 4), 48.0)
        _, f_rep1 = gate(y_t, h_bar, skill, dt_48, torch.ones(2, 4))
        _, f_rep20 = gate(y_t, h_bar, skill, dt_48, torch.full((2, 4), 20.0))
        self.assertTrue(bool((f_rep20 > f_rep1).all().item()))

        gate_nostab = CoupledMemoryForgettingGate(
            num_skills=10, hidden_dim=16, forgetting_init=-1.0, use_stability=False
        )
        _, f_ns_1 = gate_nostab(y_t, h_bar, skill, dt_48, torch.ones(2, 4))
        _, f_ns_20 = gate_nostab(y_t, h_bar, skill, dt_48, torch.full((2, 4), 20.0))
        self.assertLess((f_ns_20 - f_ns_1).abs().max().item(), 1e-6)

        # 4) Decoupled baseline: large-gap limit depends only on (b_c, h_bar), not y_t
        with torch.no_grad():
            gate.decay_rate.weight[1:].fill_(5.0)
        dt_inf = torch.full((2, 4), 1e9)
        y_a = torch.randn(2, 4, 16)
        y_b = torch.randn(2, 4, 16) * 10.0 + 5.0
        out_a, f_inf = gate(y_a, h_bar, skill, dt_inf, torch.ones(2, 4))
        out_b, _ = gate(y_b, h_bar, skill, dt_inf, torch.ones(2, 4))
        h_base_expected = gate.concept_baseline(skill) + gate.student_base_proj(h_bar)
        self.assertLess(f_inf.abs().max().item(), 1e-5)
        self.assertLess((out_a - h_base_expected).abs().max().item(), 1e-4)
        self.assertLess((out_a - out_b).abs().max().item(), 1e-4)

        # Zero baseline mode converges to 0
        gate_zero = CoupledMemoryForgettingGate(
            num_skills=10, hidden_dim=16, forgetting_init=5.0, baseline_mode="zero"
        )
        out_zero, _ = gate_zero(y_a, h_bar, skill, dt_inf, torch.ones(2, 4))
        self.assertLess(out_zero.abs().max().item(), 1e-4)

        # 5) Equivalence: use_forgetting=False matches (use_attn_decay=False, use_state_decay=False)
        torch.manual_seed(55)
        m_base = self._build_model(use_forgetting=False)
        torch.manual_seed(55)
        m_disabled = self._build_model(use_forgetting=True, use_attn_decay=False, use_state_decay=False)
        m_base.eval()
        m_disabled.eval()
        batch = _make_synthetic_batch(bsz=2, seq_len=15, num_items=self.num_items, num_skills=self.num_skills, seed=4)
        with torch.no_grad():
            diff = (m_base(batch)["logits"] - m_disabled(batch)["logits"]).abs().max().item()
        self.assertLess(diff, 1e-6)

    def test_cm_tfg_dual_path_gradients_and_global_isolation(self):
        batch = _make_synthetic_batch(bsz=4, seq_len=20, num_items=self.num_items, num_skills=self.num_skills, seed=5)

        # 1) Stage 1 only (NoStateDecay): decay_rate and cross_scale receive finite non-zero grads
        m_s1 = self._build_model(use_attn_decay=True, use_state_decay=False, use_stability=False)
        m_s1.train()
        out_s1 = m_s1(batch)
        loss_s1 = F.binary_cross_entropy_with_logits(out_s1["logits"], batch["label"].float())
        loss_s1.backward()
        self.assertIsNotNone(m_s1.forget_gate.decay_rate.weight.grad)
        self.assertTrue(torch.isfinite(m_s1.forget_gate.decay_rate.weight.grad).all().item())
        self.assertGreater(m_s1.forget_gate.decay_rate.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(m_s1.forget_gate.cross_scale.grad)
        self.assertGreater(m_s1.forget_gate.cross_scale.grad.abs().sum().item(), 0.0)

        # 2) Stage 2 only (NoAttnDecay): decay_rate and stability_rate receive finite non-zero grads
        m_s2 = self._build_model(use_attn_decay=False, use_state_decay=True, use_stability=True)
        m_s2.train()
        out_s2 = m_s2(batch)
        loss_s2 = F.binary_cross_entropy_with_logits(out_s2["logits"], batch["label"].float())
        loss_s2.backward()
        self.assertIsNotNone(m_s2.forget_gate.decay_rate.weight.grad)
        self.assertTrue(torch.isfinite(m_s2.forget_gate.decay_rate.weight.grad).all().item())
        self.assertGreater(m_s2.forget_gate.decay_rate.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(m_s2.forget_gate.stability_rate.weight.grad)
        self.assertGreater(m_s2.forget_gate.stability_rate.weight.grad.abs().sum().item(), 0.0)

        # 3) Full CM-TFG: all core modules receive finite non-zero gradients
        m_full = self._build_model()
        m_full.train()
        out_full = m_full(batch)
        self.assertTrue(torch.isfinite(out_full["logits"]).all().item())
        self.assertTrue(torch.isfinite(out_full["retention"]).all().item())
        loss_full = F.binary_cross_entropy_with_logits(out_full["logits"], batch["label"].float())
        loss_full.backward()
        for name, p in m_full.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad in {name}")
        for param_name, param in [
            ("decay_rate", m_full.forget_gate.decay_rate.weight),
            ("stability_rate", m_full.forget_gate.stability_rate.weight),
            ("cross_scale", m_full.forget_gate.cross_scale),
            ("concept_baseline", m_full.forget_gate.concept_baseline.weight),
            ("student_base_proj", m_full.forget_gate.student_base_proj.weight),
            ("kan", m_full.kan.layers[0].spline_weight),
            ("resp_embeds", m_full.resp_embeds.weight),
        ]:
            self.assertIsNotNone(param.grad, f"Missing grad for {param_name}")
            self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero grad for {param_name}")

        # 4) Global scope isolation: global params receive grads, per-concept tables do NOT
        m_glob = self._build_model(param_scope="global")
        m_glob.train()
        loss_glob = F.binary_cross_entropy_with_logits(m_glob(batch)["logits"], batch["label"].float())
        loss_glob.backward()
        for param_name, param in [
            ("global_decay", m_glob.forget_gate.global_decay),
            ("global_stability", m_glob.forget_gate.global_stability),
            ("global_baseline", m_glob.forget_gate.global_baseline),
        ]:
            self.assertIsNotNone(param.grad, f"Missing grad for {param_name}")
            self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero grad for {param_name}")
        for param_name, param in [
            ("decay_rate", m_glob.forget_gate.decay_rate.weight),
            ("stability_rate", m_glob.forget_gate.stability_rate.weight),
            ("concept_baseline", m_glob.forget_gate.concept_baseline.weight),
        ]:
            if param.grad is not None:
                self.assertEqual(param.grad.abs().sum().item(), 0.0, f"Unexpected grad in {param_name} under global scope")

    def test_runner_param_groups_and_eval_strata(self):
        from run_causal import build_parser, evaluate_model, split_optimizer_params

        args = build_parser().parse_args([])
        self.assertEqual(args.interval_mode, "skill")
        self.assertEqual(args.param_scope, "concept")
        self.assertEqual(args.baseline_mode, "dual")
        self.assertAlmostEqual(args.fg_lr, 5e-3, places=7)

        base_p, fg_p = split_optimizer_params(self.model)
        self.assertGreater(len(base_p), 0)
        self.assertGreater(len(fg_p), 0)
        total = sum(p.numel() for p in base_p) + sum(p.numel() for p in fg_p)
        expected = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertEqual(total, expected)

        batch = _make_synthetic_batch(bsz=4, seq_len=25, num_items=self.num_items, num_skills=self.num_skills, seed=9)
        res = evaluate_model(self.model, [batch], torch.device("cpu"))
        for key in (
            "AUC", "ECE", "first_exposure", "skill_le1h", "skill_1h_24h", "skill_gt24h",
            "lambda_stats", "beta_stats", "cross_alpha",
        ):
            self.assertIn(key, res)

    def test_interpretability_correlation_helper(self):
        from analyze_cm_tfg_interpretability import (
            compute_empirical_concept_stats,
            evaluate_interpretability_correlations,
        )

        rows = []
        for skill_id in range(5):
            # Each skill has 15 short-gap and 15 long-gap follow-up rows after a correct response
            drop = 0.05 * (skill_id + 1)
            for u in range(15):
                uid = skill_id * 100 + u
                rows.append({"user_id": uid, "item_id": skill_id, "skill_id": skill_id, "timestamp": 0.0, "correct": 1})
                rows.append({"user_id": uid, "item_id": skill_id, "skill_id": skill_id, "timestamp": 600.0, "correct": 1})
                # Long gap (>24h): higher skill_id drops more often
                long_correct = 1 if (u / 15.0) >= drop else 0
                rows.append({
                    "user_id": uid,
                    "item_id": skill_id,
                    "skill_id": skill_id,
                    "timestamp": 600.0 + 48 * 3600.0,
                    "correct": long_correct,
                })
        df = pd.DataFrame(rows)
        stats_df = compute_empirical_concept_stats(df, min_short=5, min_long=5)
        self.assertEqual(len(stats_df), 5)
        self.assertIn("forgetting_drop", stats_df.columns)

        report = evaluate_interpretability_correlations(self.model, df, min_short=5, min_long=5)
        self.assertIn("lambda_vs_forgetting_drop", report)
        self.assertIn("beta_vs_consolidation_gain", report)
        self.assertIn("baseline_vs_mean_acc", report)
        self.assertEqual(report["n_concepts_forgetting"], 5)

    def test_baselines_causality_and_eval_alignment(self):
        from run_baselines import build_model, evaluate_baseline, forward_baseline_batch

        batch = _make_synthetic_batch(bsz=4, seq_len=25, num_items=self.num_items, num_skills=self.num_skills, seed=11)
        cutoff = 10
        mutated = {k: v.clone() for k, v in batch.items()}
        rng = np.random.RandomState(77)
        tail = 25 - (cutoff + 1)
        mutated["item"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_items + 1, size=(4, tail))).long()
        mutated["skill"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_skills + 1, size=(4, tail))).long()
        mutated["prev_item"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_items + 1, size=(4, tail))).long()
        mutated["prev_skill"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, self.num_skills + 1, size=(4, tail))).long()
        mutated["prev_resp"][:, cutoff + 1 :] = torch.from_numpy(rng.randint(1, 3, size=(4, tail))).long()
        mutated["dt_prev"][:, cutoff + 1 :] = torch.rand(4, tail) * 100.0
        mutated["dt_skill"][:, cutoff + 1 :] = torch.rand(4, tail) * 200.0
        mutated["rep_skill"][:, cutoff + 1 :] = torch.rand(4, tail) * 10.0

        dev = torch.device("cpu")
        for m_name in ("dkt", "dkt_f", "dkvmn", "sakt", "akt", "folibikt"):
            torch.manual_seed(3)
            m = build_model(m_name, self.num_items, self.num_skills, max_length=25)
            m.eval()
            with torch.no_grad():
                orig = forward_baseline_batch(m, batch, dev)
                new = forward_baseline_batch(m, mutated, dev)
            max_diff = (orig[:, : cutoff + 1] - new[:, : cutoff + 1]).abs().max().item()
            self.assertLess(max_diff, 1e-5, f"Baseline {m_name} leaked future tokens: max_diff={max_diff}")

            res = evaluate_baseline(m, [batch], dev)
            for key in ("AUC", "ACC", "RMSE", "ECE", "Brier", "first_exposure", "skill_le1h", "skill_1h_24h", "skill_gt24h", "le24h", "gt24h"):
                self.assertIn(key, res, f"Missing {key} in baseline {m_name} eval")


if __name__ == "__main__":
    unittest.main()
