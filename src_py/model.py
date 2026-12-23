# -*- coding: utf-8 -*-
"""与 C 端逐项对齐的 Decoder-only 模型。

对齐点（任何一条改了，C 端就必须跟着改）：
1. 注意力没有 bias（C 的 loader 不读 in_proj_bias / out_proj.bias）
2. Pre-LN：x = x + attn(ln1(x)); x = x + ffn(ln2(x))
3. 缩放点积：QK^T / sqrt(d_head)，掩码用 -1e9（不是 -inf）
4. FFN：Linear(d,4d) -> ReLU -> Linear(4d,d)，带 bias
5. 词嵌入 + 可学习位置嵌入，直接相加，不做 sqrt(d) 缩放
6. 输出层与词嵌入共享权重，等价于 logits = x @ E^T
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        att = att.masked_fill(mask, -1e9)          # 与 C 的 -1e9f 一致
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class MiniLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff,
                 seq_len=256, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.d_model = d_model
        # GPT 式初始化：初始 loss 约 ln(V)，而不是几十上百
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def num_params(self):
        n = sum(p.numel() for p in self.parameters())
        return n + self.wte.weight.numel()   # 输出层共享，但 C 端会单独存一份

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.seq_len:
            raise ValueError(f"T={T} > seq_len={self.seq_len}")
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = F.linear(x, self.wte.weight)     # 权重共享
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size),
                                   targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=50, temperature=0.8,
                 top_k=40, repetition_penalty=1.15, forbid=()):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.seq_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if repetition_penalty != 1.0:
                for t in set(idx[0, -64:].tolist()):
                    if logits[0, t] > 0:
                        logits[0, t] /= repetition_penalty
                    else:
                        logits[0, t] *= repetition_penalty
            for t in forbid:
                logits[0, t] = -1e9
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -1e9
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


def build(preset, vocab_size, seq_len=256, dropout=0.1):
    cfg = dict(preset)
    return MiniLM(vocab_size=vocab_size, seq_len=seq_len, dropout=dropout, **cfg)
