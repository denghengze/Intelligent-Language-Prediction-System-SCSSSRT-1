# -*- coding: utf-8 -*-
"""把 src_c/model.h 改成 10M 配置（320/5/7/6000）。

用法：
    python fix_model_h.py            # 实际修改（自动备份 model.h.bak）
    python fix_model_h.py --dry-run  # 只看会改成什么
"""
import argparse
import re
import shutil
from pathlib import Path

import config

TARGET = {
    "D_MODEL": 320,
    "N_HEADS": 5,
    "N_LAYERS": 7,
    "VOCAB_SIZE": 6000,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    p = Path(config.C_DIR) / "model.h"
    if not p.exists():
        raise SystemExit(f"找不到 {p}")
    text = p.read_text(encoding="utf-8")
    new = text
    for key, val in TARGET.items():
        new, n = re.subn(rf"(#define\s+{key}\s+)\d+", rf"\g<1>{val}", new)
        if n == 0:
            raise SystemExit(f"model.h 里没有找到 #define {key}")

    print("将修改：")
    for key, val in TARGET.items():
        old = re.search(rf"#define\s+{key}\s+(\d+)", text)
        print(f"  {key}: {old.group(1) if old else '?'} -> {val}")

    if args.dry_run:
        print("dry-run，不写入")
        return
    if new == text:
        print("已经是目标配置，无需修改")
        return

    shutil.copyfile(p, p.with_suffix(".h.bak"))
    p.write_text(new, encoding="utf-8")
    print(f"已写入 {p}，旧文件备份为 {p.name}.bak")


if __name__ == "__main__":
    main()
