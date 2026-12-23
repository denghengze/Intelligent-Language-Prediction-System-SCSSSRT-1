# -*- coding: utf-8 -*-
"""原始中文文本 -> 清洗 -> 字符级 5000 词表 -> tokens.bin

用法：
    python prepare_data.py --input D:/.../src/data/test.txt
    python prepare_data.py --input raw.txt --max-chars 20000000
"""
import argparse
import hashlib
import json
import re
import sys
from array import array
from collections import Counter
from pathlib import Path

import config


def clean_text(text: str) -> str:
    # 只保留汉字、中文标点和换行（与项目原来的清洗规则一致）
    text = re.sub(r"[^\u4e00-\u9fa5，。！？、；：“”‘’（）《》—…\n]", "", text)
    # 英文/数字被删掉后留下的空括号
    text = re.sub(r"[（(]\s*[）)]", "", text)
    # 连续空行压成一个
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(Path(r"D:/Github_Projects/mini-languange-model/src/data/test.txt")))
    ap.add_argument("--out-dir", default=str(config.DATA_DIR))
    ap.add_argument("--vocab-size", type=int, default=config.TARGET_VOCAB)
    ap.add_argument("--max-chars", type=int, default=0, help="只取前 N 个字符，0 表示全部")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[提示] 大数据建议用 clean_corpus.py -> build_vocab.py -> tokenize_corpus.py（见 DATA_README.md）")
    print(f"[1/4] 读取 {args.input}")
    raw = Path(args.input).read_text(encoding="utf-8", errors="ignore")
    if args.max_chars:
        raw = raw[: args.max_chars]
    print(f"      原始长度 {len(raw):,} 字符")

    text = clean_text(raw)
    src_hash = hashlib.sha1(raw.encode("utf-8")).hexdigest()
    del raw
    print(f"[2/4] 清洗后 {len(text):,} 字符")

    counter = Counter(text)
    print(f"      不同字符 {len(counter):,} 个")
    n_extra = max(0, args.vocab_size - 4)
    most = counter.most_common(n_extra)
    vocab = {"<pad>": config.PAD, "<bos>": config.BOS,
             "<eos>": config.EOS, "<unk>": config.UNK}
    for i, (ch, _freq) in enumerate(most):
        vocab[ch] = i + 4
    vocab_size = len(vocab)
    if vocab_size < args.vocab_size:
        print(f"      [警告] 语料只出现 {vocab_size} 个不同字符，词表将小于 {args.vocab_size}；"
              f"C 端 VOCAB_SIZE 必须改成 {vocab_size}")
    print(f"      词表大小 {vocab_size}")

    vocab_path = out_dir / "vocab.json"
    if vocab_path.exists():
        bak = vocab_path.with_suffix(".json.bak")
        vocab_path.replace(bak)
        print(f"[提示] 旧词表已备份到 {bak}；旧权重与新词表可能不兼容")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=0)

    print("[3/4] 编码为 token id")
    ids = array("H", (vocab.get(ch, config.UNK) for ch in text))
    with open(out_dir / "tokens.bin", "wb") as f:
        ids.tofile(f)
    n_tokens = len(ids)
    print(f"      token 数 {n_tokens:,}，文件 {Path(out_dir / 'tokens.bin').stat().st_size / 1e6:.1f} MB")

    meta = {
        "vocab_size": vocab_size,
        "n_tokens": n_tokens,
        "seq_len": config.SEQ_LEN,
        "source": str(args.input),
        "input_sha1": src_hash,
        "unk_ratio": sum(1 for t in ids if t == config.UNK) / max(1, n_tokens),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[4/4] 完成：{out_dir}")
    print(f"      UNK 比例 {meta['unk_ratio'] * 100:.3f}%")
    print(f"      训练前请确认 C 端 VOCAB_SIZE = {vocab_size}")


if __name__ == "__main__":
    sys.exit(main())
