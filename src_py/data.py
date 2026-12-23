# -*- coding: utf-8 -*-
"""tokens.bin 的 memmap 读取与随机 batch。"""
from pathlib import Path

import numpy as np
import torch


class TokenData:
    def __init__(self, data_dir, seq_len, val_frac=0.01):
        self.path = Path(data_dir) / "tokens.bin"
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        n = len(self.tokens)
        self.seq_len = seq_len
        self.n_tokens = n
        self.val_start = max(seq_len + 2, int(n * (1.0 - val_frac)))

    def get_batch(self, split, batch_size, device):
        lo, hi = (0, self.val_start) if split == "train" else (self.val_start, self.n_tokens)
        if hi - lo <= self.seq_len + 1:
            raise ValueError("验证集太小，减少 val_frac 或提供更多数据")
        ix = np.random.randint(lo, hi - self.seq_len - 1, size=batch_size)
        x = np.stack([self.tokens[i:i + self.seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.tokens[i + 1:i + 1 + self.seq_len] for i in ix]).astype(np.int64)
        x = torch.from_numpy(x).to(device, non_blocking=True)
        y = torch.from_numpy(y).to(device, non_blocking=True)
        return x, y
