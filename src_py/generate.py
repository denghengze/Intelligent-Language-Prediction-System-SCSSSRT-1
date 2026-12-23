# -*- coding: utf-8 -*-
"""PyTorch 侧参考生成（与 C 端同一套权重、同一套算式）。

用于在导出前先确认模型本身能生成什么，避免把模型问题和 C 问题混在一起。
"""
import argparse
import json
from pathlib import Path

import torch

import config
from model import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(config.CKPT_DIR / "best.pt"))
    ap.add_argument("--data-dir", default=str(config.TOKENS_DIR))
    ap.add_argument("--prompt", default="我")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--rep", type=float, default=1.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu")
    preset = config.PRESETS[ck["preset"]]
    V = ck["vocab_size"]
    model = build(preset, V, ck.get("seq_len", config.SEQ_LEN), dropout=0.0)
    model.load_state_dict(ck["model"])
    model.eval()

    vocab = json.load(open(Path(args.data_dir) / "vocab.json", encoding="utf-8"))
    inv = {v: k for k, v in vocab.items()}
    ids = [vocab.get(ch, config.UNK) for ch in args.prompt]
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(x, max_new_tokens=args.n, temperature=args.temperature,
                         top_k=args.top_k, repetition_penalty=args.rep,
                         forbid=(config.PAD, config.BOS, config.EOS, config.UNK))
    text = "".join(inv.get(int(i), "?") for i in out[0].tolist())
    print(text)


if __name__ == "__main__":
    main()
