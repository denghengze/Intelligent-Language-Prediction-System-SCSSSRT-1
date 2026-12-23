# -*- coding: utf-8 -*-
"""校验 weights.bin 是否与 PyTorch 模型一致（不依赖 C 编译器）。

做两件事：
1. 按 C 的读取顺序把 bin 还原成数组，逐个和 state_dict 比对；
2. 用 numpy 按 C 的算式跑一遍前向，和 torch 的 logits 比对。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import config
from model import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(config.CKPT_DIR / "best.pt"))
    ap.add_argument("--bin", default=str(config.CKPT_DIR / "weights.bin"))
    ap.add_argument("--seq-len", type=int, default=32)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    preset = config.PRESETS[ck["preset"]]
    V = ck["vocab_size"]
    model = build(preset, V, ck.get("seq_len", config.SEQ_LEN), dropout=0.0)
    model.load_state_dict(ck["model"])
    model.eval()

    d, L, H = preset["d_model"], preset["n_layers"], preset["n_heads"]
    dh, ff = d // H, preset["d_ff"]
    raw = np.fromfile(args.bin, dtype=np.uint8)
    hdr = np.frombuffer(raw[:16].tobytes(), dtype="<i4")
    assert tuple(hdr) == (V, d, L, ff), f"header 不对: {hdr}"

    pos = 16

    def take(shape):
        nonlocal pos
        n = int(np.prod(shape))
        a = np.frombuffer(raw[pos:pos + 4 * n].tobytes(), dtype="<f4").reshape(shape).copy()
        pos += 4 * n
        return a

    ok = True

    def cmp(name, a, b):
        nonlocal ok
        diff = float(np.max(np.abs(a - b)))
        if diff > 1e-6:
            ok = False
            print(f"  ✗ {name} max|Δ|={diff:.2e}")
        return diff

    seq_len = ck.get("seq_len", config.SEQ_LEN)
    wte = take((V, d))
    wpe = take((seq_len, d))
    cmp("wte", wte, model.wte.weight.detach().numpy())
    cmp("wpe", wpe, model.wpe.weight.detach().numpy())

    layers = []
    for li in range(L):
        ln1w = take((d,)); ln1b = take((d,))
        q_heads, k_heads, v_heads = [], [], []
        for _h in range(H):                      # 与 export/loader 一致：逐头 Q,K,V
            q_heads.append(take((d, dh)))
            k_heads.append(take((d, dh)))
            v_heads.append(take((d, dh)))
        qT = np.concatenate(q_heads, axis=1)
        kT = np.concatenate(k_heads, axis=1)
        vT = np.concatenate(v_heads, axis=1)
        Wo = take((d, d))
        ln2w = take((d,)); ln2b = take((d,))
        W1 = take((d, ff)); b1 = take((ff,))
        W2 = take((ff, d)); b2 = take((d,))
        blk = model.blocks[li]
        cmp(f"L{li}.ln1w", ln1w, blk.ln1.weight.detach().numpy())
        cmp(f"L{li}.ln1b", ln1b, blk.ln1.bias.detach().numpy())
        qkv = blk.attn.qkv.weight.detach().numpy()
        cmp(f"L{li}.Wq", qT, qkv[:d].T)
        cmp(f"L{li}.Wk", kT, qkv[d:2 * d].T)
        cmp(f"L{li}.Wv", vT, qkv[2 * d:].T)
        cmp(f"L{li}.Wo", Wo, blk.attn.proj.weight.detach().numpy().T)
        cmp(f"L{li}.W1", W1, blk.ffn[0].weight.detach().numpy().T)
        cmp(f"L{li}.b1", b1, blk.ffn[0].bias.detach().numpy())
        cmp(f"L{li}.W2", W2, blk.ffn[2].weight.detach().numpy().T)
        cmp(f"L{li}.b2", b2, blk.ffn[2].bias.detach().numpy())
        layers.append((ln1w, ln1b, qT, kT, vT, Wo, ln2w, ln2b, W1, b1, W2, b2))

    lnfw = take((d,)); lnfb = take((d,))
    lm = take((d, V))
    cmp("ln_f.w", lnfw, model.ln_f.weight.detach().numpy())
    cmp("ln_f.b", lnfb, model.ln_f.bias.detach().numpy())
    cmp("lm_head", lm, model.wte.weight.detach().numpy().T)
    print(f"参数逐项比对：{'全部一致 ✓' if ok else '存在不一致 ✗'}，共 {pos} 字节")

    # ---------- numpy 前向，按 C 的算式 ----------
    T = args.seq_len
    rng = np.random.default_rng(0)
    ids = rng.integers(4, V, size=T)
    x = wte[ids] + wpe[:T]

    def ln(v, g, b, eps=1e-5):
        mu = v.mean(-1, keepdims=True)
        var = v.var(-1, keepdims=True)
        return (v - mu) / np.sqrt(var + eps) * g + b

    def softmax(v):
        v = v - v.max(-1, keepdims=True)
        e = np.exp(v)
        return e / e.sum(-1, keepdims=True)

    mask = np.triu(np.ones((T, T), dtype=bool), 1)
    for (ln1w, ln1b, qT, kT, vT, Wo, ln2w, ln2b, W1, b1, W2, b2) in layers:
        xn = ln(x, ln1w, ln1b)
        heads = []
        for h in range(H):
            q = xn @ qT[:, h * dh:(h + 1) * dh]
            k = xn @ kT[:, h * dh:(h + 1) * dh]
            v = xn @ vT[:, h * dh:(h + 1) * dh]
            s = q @ k.T / np.sqrt(dh)
            s[mask] = -1e9
            heads.append(softmax(s) @ v)
        x = x + np.concatenate(heads, axis=1) @ Wo
        xn = ln(x, ln2w, ln2b)
        x = x + np.maximum(xn @ W1 + b1, 0) @ W2 + b2

    logits_np = ln(x, lnfw, lnfb) @ lm

    with torch.no_grad():
        logits_t = model(torch.tensor(ids)[None])[0].numpy()
    diff = float(np.max(np.abs(logits_np - logits_t)))
    print(f"numpy 前向 vs torch：max|Δ|={diff:.2e}  "
          f"{'✓' if diff < 1e-3 else '✗'}")
    sys.exit(0 if ok and diff < 1e-3 else 1)


if __name__ == "__main__":
    main()
