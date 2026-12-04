# -*- coding: utf-8 -*-
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.modular.ISA import IA, SA, BiLSTM, FFN
from models.modular.kan import KAN
from utils.config import *


def future_mask(seq_length):
    mask = np.triu(np.ones((1, seq_length, seq_length)), k=1).astype('bool')
    return torch.from_numpy(mask)


class TimeForgettingGate(nn.Module):
    def __init__(self, num_skills: int, hidden_dim: int = 128, init_val: float = -3.0, mode: str = 'adaptive'):
        super().__init__()
        self.mode = mode
        self.decay_rate = nn.Embedding(num_skills + 1, 1, padding_idx=0)
        nn.init.constant_(self.decay_rate.weight, init_val)
        with torch.no_grad():
            self.decay_rate.weight[0].zero_()
        self.global_decay = nn.Parameter(torch.tensor([init_val], dtype=torch.float32))
        self.forget_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h_prev: torch.Tensor, skill_ids: torch.Tensor, delta_t: torch.Tensor):
        """
        h_prev:    [N, 1, 128]
        skill_ids: [N]
        delta_t:   [N, 1] (hours)
        """
        tau = torch.log1p(torch.clamp(delta_t, min=0.0)).unsqueeze(-1)  # [N, 1, 1]
        if self.mode == 'global':
            lam = F.softplus(self.global_decay).view(1, 1, 1).expand(skill_ids.shape[0], 1, 1)
        else:
            lam = F.softplus(self.decay_rate(skill_ids)).unsqueeze(-1)  # [N, 1, 1]
        f = torch.exp(-lam * tau)                                       # [N, 1, 1]
        if self.mode == 'zero_base':
            return f * h_prev                                           # [N, 1, 128]
        h_base = self.forget_proj(h_prev)                               # [N, 1, 128]
        h_tilde = f * h_prev + (1.0 - f) * h_base                       # [N, 1, 128]
        return h_tilde


class DDKC(nn.Module):
    def __init__(self, num_items, num_skills, embed_size, num_attn_layers, num_heads,
                 encode_pos, max_pos, drop_prob):
        super(DDKC, self).__init__()
        self.embed_size = embed_size
        self.encode_pos = encode_pos

        # Embedding
        self.item_embeds = nn.Embedding(num_items + 1, embed_size // 2, padding_idx=0)
        self.skill_embeds = nn.Embedding(num_skills + 1, embed_size // 2, padding_idx=0)
        self.label_embeds = nn.Embedding(num_items + 1, 128, padding_idx=0)

        # Modules
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.KAN = KAN(width=[3, 5, 1], grid=5, k=3, device=dev, seed=0)
        self.dropout = nn.Dropout(p=drop_prob)
        self.SA = SA(INPUT_SIZE=100, HIDDEN_SIZE=128, DROPOUT_R=drop_prob, FF_SIZE=100, n_heads=num_heads)
        self.IA = IA(INPUT_SIZE=128, HIDDEN_SIZE=128, DROPOUT_R=drop_prob, FF_SIZE=100, n_heads=num_heads)
        self.IA_alpha = IA(INPUT_SIZE=1, HIDDEN_SIZE=128, DROPOUT_R=drop_prob, FF_SIZE=100, n_heads=num_heads)
        self.SA_KT = SA(INPUT_SIZE=128, HIDDEN_SIZE=128, DROPOUT_R=drop_prob, FF_SIZE=100, n_heads=num_heads)
        self.IA_KT = IA(INPUT_SIZE=128, HIDDEN_SIZE=128, DROPOUT_R=drop_prob, FF_SIZE=100, n_heads=num_heads)
        self.lstm = BiLSTM(input_size=128, hidden_size=256, output_size=128)
        self.ffn = FFN(HIDDEN_SIZE=128, FF_SIZE=100, DROPOUT_R=drop_prob)
        self.forget_gate = TimeForgettingGate(
            num_skills=num_skills,
            hidden_dim=128,
            init_val=getattr(args, 'forgetting_init', -3.0),
            mode=getattr(args, 'forgetting_mode', 'adaptive'),
        )

        # Linear out
        self.lin_in = nn.Linear(2 * embed_size, embed_size)
        self.lin_sl = nn.Linear(in_features=128, out_features=128, bias=False)
        self.lin_out = nn.Linear(in_features=128, out_features=1, bias=False)

        # Stable learning buffer
        self.register_buffer('pre_weight1', torch.ones(args.batch_size, 1))

    def get_dyn_diff(self, d_count, d_correct, d_skill_correct):
        compre_difficulty = torch.cat(
            [d_count.unsqueeze(-1), d_correct.unsqueeze(-1), d_skill_correct.unsqueeze(-1)], dim=-1
        )
        compre_difficulties = compre_difficulty.view(-1, compre_difficulty.shape[-1])
        dyn_compre_difficulty = self.KAN(compre_difficulties)
        max_value, _ = torch.max(dyn_compre_difficulty, dim=0)
        min_value, _ = torch.min(dyn_compre_difficulty, dim=0)
        denom = torch.clamp(max_value - min_value, min=1e-8)
        dyn_compre_difficulty = (dyn_compre_difficulty - min_value) / denom
        return dyn_compre_difficulty, compre_difficulty, compre_difficulties

    def get_embs(self, item_inputs, skill_inputs):
        item_input = self.item_embeds(item_inputs.long())
        skill_input = self.skill_embeds(skill_inputs.long())
        return item_input, skill_input

    def get_kcs(self, item_inputs, skill_inputs, level_inputs):
        q_t = self.SA(item_inputs)[0]
        s_t = self.SA(skill_inputs)[0]
        qs_t = self.IA(q_t, s_t)[0]
        c_t, c_t_weight = self.IA_alpha(level_inputs, qs_t)
        c_t = self.lstm(c_t)
        return c_t, c_t_weight

    def kt_perception(self, c_t, skill_input=None, delta_t=None):
        B, L, D = c_t.shape
        c_1 = c_t.reshape(B * L, 1, D)
        c_2 = torch.cat((c_t[:, 1:, :], c_t[:, :1, :]), dim=1).reshape(B * L, 1, D)

        h_i = self.SA_KT(c_1)[0]  # [B*L, 1, 128]
        h_j = self.SA_KT(c_2)[0]  # [B*L, 1, 128]

        if (delta_t is not None) and (skill_input is not None):
            dt_shifted = torch.cat((delta_t[:, 1:], torch.zeros_like(delta_t[:, :1])), dim=1).reshape(B * L, 1)
            sk_shifted = torch.cat((skill_input[:, 1:], skill_input[:, :1]), dim=1).long().reshape(B * L)
            h_i = self.forget_gate(h_i, sk_shifted, dt_shifted)

        h_ij = self.IA_KT(h_i, h_j)[0]
        y = self.SA_KT(h_ij)[0].reshape(B, L, D)
        return y

    def forward(self, item_input, skill_input, label_input, d_count=None, d_correct=None,
                d_skill_correct=None, pre_weight=None, delta_t=None):
        dyn_compre_difficulty, compre_difficulty, compre_difficulties = self.get_dyn_diff(
            d_count, d_correct, d_skill_correct
        )
        mean_dyn_compre_difficulty = 0.0 if self.training else dyn_compre_difficulty.mean().item()

        item_inputs, skill_inputs = self.get_embs(item_input, skill_input)
        pre_labelout = self.label_embeds(label_input.long())
        level_inputs = dyn_compre_difficulty.view(
            compre_difficulty.shape[0],
            compre_difficulties.shape[0] // compre_difficulty.shape[0],
            dyn_compre_difficulty.shape[-1],
        )

        c_t, c_t_weight = self.get_kcs(item_inputs, skill_inputs, level_inputs)
        y = self.kt_perception(c_t, skill_input=skill_input, delta_t=delta_t)

        if pre_weight is not None:
            residual = torch.mul(c_t, pre_weight.unsqueeze(1))
            outputs = y + self.dropout(F.relu(self.lin_sl(residual)))
            outputs = self.dropout(F.relu(self.ffn(outputs)))
        else:
            outputs = y + self.dropout(F.relu(self.lin_sl(c_t)))
            outputs = self.dropout(F.relu(self.ffn(outputs)))

        return self.lin_out(outputs), c_t, pre_labelout, c_t_weight, mean_dyn_compre_difficulty
