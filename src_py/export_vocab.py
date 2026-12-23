# -*- coding: utf-8 -*-
"""把 vocab.json 写成 C 端的 vocab_dict.h。

统一用 \\xHH 字节转义，避免源码编码、引号、反斜杠带来的问题。
"""
import json
from pathlib import Path

import config


def main():
    data_dir = Path(config.VOCAB_DIR)
    vocab = json.load(open(data_dir / "vocab.json", encoding="utf-8"))
    inv = {v: k for k, v in vocab.items()}
    size = len(vocab)
    out = Path(config.C_DIR) / "vocab_dict.h"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        bak = out.with_suffix(out.suffix + ".bak")
        out.replace(bak)
        print(f"旧词表头已备份到 {bak}")

    with open(out, "w", encoding="utf-8") as f:
        f.write("#ifndef VOCAB_DICT_H\n#define VOCAB_DICT_H\n\n")
        f.write(f"#ifndef VOCAB_SIZE\n#define VOCAB_SIZE {size}\n#endif\n\n")
        f.write("static const char* vocab_dict[] = {\n")
        for i in range(size):
            ch = inv.get(i, "?")
            if i < 4:                      # <pad> <bos> <eos> <unk>
                literal = ch
            else:
                literal = "".join(f"\\x{b:02x}" for b in ch.encode("utf-8"))
            f.write(f'    "{literal}", // {i}\n')
        f.write("};\n\n#endif\n")
    print(f"已生成 {out}，VOCAB_SIZE={size}")
    print("把 C 端 VOCAB_SIZE 改成这个值，并把这个文件放进 src_c/")


if __name__ == "__main__":
    main()
