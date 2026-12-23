# -*- coding: utf-8 -*-
"""按 C 端 loader.c 的读取顺序导出 weights.bin。

顺序（必须与 loader.c 完全一致）：
    header: V, d_model, n_layers, d_ff          (4 × int32)
    wte                                       [V, d]
    wpe                                       [T, d]
    for each layer:
        ln1.weight, ln1.bias                  [d], [d]
        for each head: Wq, Wk, Wv             [d, d_head] × 3
        Wo                                    [d, d]
        ln2.weight, ln2.bias                  [d], [d]
        W1^T, b1, W2^T, b2                    [d,ff], [ff], [ff,d], [d]
    ln_f.weight, ln_f.bias                    [d], [d]
    lm_head^T                                 [d, V]

注意：注意力没有 bias，所以这里不写 in_proj_bias / out_proj.bias。
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

import config
from model import build


def _f32(t):
    return t.detach().float().cpu().numpy().astype("<f4", copy=False).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(config.CKPT_DIR / "best.pt"))
    ap.add_argument("--data-dir", default=str(config.TOKENS_DIR))
    ap.add_argument("--out", default=str(config.CKPT_DIR / "weights.bin"))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    preset = config.PRESETS[ck["preset"]]
    vocab_size = ck["vocab_size"]
    seq_len = ck.get("seq_len", config.SEQ_LEN)
    model = build(preset, vocab_size, seq_len, dropout=0.0)
    model.load_state_dict(ck["model"])
    model.eval()

    d = preset["d_model"]
    L = preset["n_layers"]
    H = preset["n_heads"]
    dh = d // H
    ff = preset["d_ff"]

    meta_path = Path(args.data_dir) / "meta.json"
    if meta_path.exists():
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta["vocab_size"] != vocab_size:
            raise SystemExit(f"词表不一致：checkpoint={vocab_size}，当前数据={meta['vocab_size']}；"
                             "请用同一份数据重新训练，或换回对应 checkpoint")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        bak = out.with_suffix(out.suffix + ".bak")
        out.replace(bak)
        print(f"旧权重已备份到 {bak}")
    with open(out, "wb") as f:
        for v in (vocab_size, d, L, ff):
            f.write(struct.pack("<i", v))
        f.write(_f32(model.wte.weight))
        f.write(_f32(model.wpe.weight))

        for blk in model.blocks:
            f.write(_f32(blk.ln1.weight))
            f.write(_f32(blk.ln1.bias))
            qkv = blk.attn.qkv.weight          # [3d, d]
            q, k, v = qkv[:d], qkv[d:2 * d], qkv[2 * d:]
            qT, kT, vT = q.T.contiguous(), k.T.contiguous(), v.T.contiguous()
            for h in range(H):
                f.write(_f32(qT[:, h * dh:(h + 1) * dh]))
                f.write(_f32(kT[:, h * dh:(h + 1) * dh]))
                f.write(_f32(vT[:, h * dh:(h + 1) * dh]))
            f.write(_f32(blk.attn.proj.weight.T))
            f.write(_f32(blk.ln2.weight))
            f.write(_f32(blk.ln2.bias))
            f.write(_f32(blk.ffn[0].weight.T))
            f.write(_f32(blk.ffn[0].bias))
            f.write(_f32(blk.ffn[2].weight.T))
            f.write(_f32(blk.ffn[2].bias))

        f.write(_f32(model.ln_f.weight))
        f.write(_f32(model.ln_f.bias))
        f.write(_f32(model.wte.weight.T))

    n_float = config.params_count(vocab_size, d, L, ff, seq_len)
    expected = 16 + 4 * n_float
    actual = out.stat().st_size
    print(f"已导出 {out}")
    print(f"参数（含重复的 lm_head） {n_float:,} 个 float = {n_float / 1e6:.2f}M")
    print(f"文件大小 {actual / 1e6:.1f} MB，预期 {expected / 1e6:.1f} MB",
          "✓" if actual == expected else "✗ 布局不一致！")

    ccfg = out.parent / "c_config.txt"
    with open(ccfg, "w", encoding="utf-8") as f:
        f.write(f"# 把 src_c/model.h 里对应宏改成下面的值，然后重新编译\n")
        f.write(f"#define SEQ_LEN    {seq_len}\n")
        f.write(f"#define D_MODEL    {d}\n")
        f.write(f"#define N_HEADS    {H}\n")
        f.write(f"#define N_LAYERS   {L}\n")
        f.write(f"#define VOCAB_SIZE {vocab_size}\n")
        f.write(f"# D_FF 在 model.h 里是 D_MODEL*4 = {ff}，不要单独改\n")
        f.write(f"# TEMPERATURE 建议 0.8\n")
    print(f"C 端宏已写入 {ccfg}")


if __name__ == "__main__":
    main()
