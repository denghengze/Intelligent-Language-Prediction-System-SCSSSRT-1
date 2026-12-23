# -*- coding: utf-8 -*-
"""一键环境自检：在 src_py 目录下运行 python check_env.py"""
import json
import re
import sys
from pathlib import Path

import config

ok = True


def line(name, cond, detail=""):
    global ok
    mark = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"[{mark}] {name}  {detail}")


print("=== Python / PyTorch ===")
print("python", sys.version.split()[0])
try:
    import torch
    print("torch", torch.__version__)
    line("CUDA 可用", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU", torch.cuda.get_device_name(0))
        cap = torch.cuda.get_device_capability(0)
        print("compute capability", cap)
        line("支持 bf16", torch.cuda.is_bf16_supported())
        if torch.cuda.get_device_name(0).lower().find("5090") >= 0:
            line("5090 需要 sm_120", cap >= (12, 0), f"当前 {cap}")
except Exception as e:
    line("import torch", False, str(e))
    print("  → 请安装 CUDA 12.8 版 PyTorch，见指南第 2 步")

print("\n=== 数据 ===")
line("TOKENS_DIR 存在", config.TOKENS_DIR.exists(), str(config.TOKENS_DIR))
line("VOCAB_DIR 存在", config.VOCAB_DIR.exists(), str(config.VOCAB_DIR))
meta_path = config.TOKENS_DIR / "meta.json"
vocab_path = config.VOCAB_DIR / "vocab.json"
tokens_path = config.TOKENS_DIR / "tokens.bin"
if meta_path.exists() and vocab_path.exists():
    meta = json.load(open(meta_path, encoding="utf-8"))
    vocab = json.load(open(vocab_path, encoding="utf-8"))
    line("词表 6000", len(vocab) == 6000, f"实际 {len(vocab)}")
    line("meta 词表一致", meta.get("vocab_size") == len(vocab), str(meta.get("vocab_size")))
    n = meta.get("n_tokens", 0)
    print(f"token 数 {n:,}")
    if tokens_path.exists():
        expect = n * 2
        actual = tokens_path.stat().st_size
        line("tokens.bin 大小", actual == expect, f"{actual:,} / 期望 {expect:,}")
    else:
        line("tokens.bin 存在", False)
else:
    line("meta.json / vocab.json", False, "请确认已拷贝 data/tokens_novel 与 data/vocab_novel")

print("\n=== C 端配置 ===")
mh = config.C_DIR / "model.h"
if mh.exists():
    t = mh.read_text(encoding="utf-8")
    for k in ("D_MODEL", "N_HEADS", "N_LAYERS", "VOCAB_SIZE", "SEQ_LEN"):
        m = re.search(rf"#define\s+{k}\s+(\d+)", t)
        print(f"{k} =", m.group(1) if m else "未找到")
    line("C 宏为 10M 配置", bool(
        re.search(r"#define\s+D_MODEL\s+320", t) and
        re.search(r"#define\s+N_HEADS\s+5", t) and
        re.search(r"#define\s+N_LAYERS\s+7", t)), "如不是，运行 python fix_model_h.py")
else:
    line("model.h 存在", False)

print("\n结果:", "全部通过，可以开始训练" if ok else "存在未通过项，请按上面提示处理")
sys.exit(0 if ok else 1)
