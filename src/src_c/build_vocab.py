# -*- coding: utf-8 -*-
"""从清洗后的分片构建字符级词表（确定性、可冻结、可自动扩表）。

规则：
- 4 个特殊符固定为 <pad>=0 <bos>=1 <eos>=2 <unk>=3；
- 其余按 (频次降序, 字符升序) 排序，保证同语料每次生成的 ID 完全一致；
- --auto-expand 时依次尝试 5000/6000/8000/10000，选第一个 UNK 比例达标的最小词表；
- 输出 vocab.json 与 meta.json（含 vocab 的 sha1、覆盖率、UNK 比例）。

用法：
    python build_vocab.py --input data/fineweb_clean --out data/fineweb_vocab \
        --vocab-size 5000 --auto-expand
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def iter_shards(in_dir: Path):
    for p in sorted(in_dir.glob("part-*.txt")):
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                yield line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="清洗后的分片目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=5000)
    ap.add_argument("--auto-expand", action="store_true")
    ap.add_argument("--max-unk", type=float, default=0.002,
                    help="自动扩表时允许的最大 UNK 比例")
    args = ap.parse_args()

    in_dir = Path(args.input)
    shards = sorted(in_dir.glob("part-*.txt"))
    if not shards:
        raise SystemExit(f"没有找到分片: {in_dir}/part-*.txt")

    counter = Counter()
    total = 0
    for line in iter_shards(in_dir):
        counter.update(line)
        total += len(line)
    distinct = len(counter)
    print(f"[scan] {len(shards)} 个分片，{total:,} 字符，{distinct:,} 个不同字符")

    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    candidates = [args.vocab_size]
    if args.auto_expand:
        candidates = sorted({args.vocab_size, 6000, 8000, 10000})

    chosen, chosen_unk = None, None
    for n in candidates:
        keep = max(0, n - len(SPECIALS))
        if keep > len(items):
            keep = len(items)
        kept = sum(f for _, f in items[:keep])
        unk = (total - kept) / max(1, total)
        print(f"  候选 vocab={n:>5}  实际={keep + len(SPECIALS):>5}  "
              f"覆盖={kept/total*100:.3f}%  UNK={unk*100:.3f}%")
        if chosen is None:
            chosen = (n, keep, unk)
        if unk <= args.max_unk:
            chosen = (n, keep, unk)
            break
        if n == candidates[-1]:
            chosen = (n, keep, unk)

    n, keep, unk = chosen
    vocab = {s: i for i, s in enumerate(SPECIALS)}
    for i, (ch, _f) in enumerate(items[:keep]):
        vocab[ch] = i + len(SPECIALS)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(vocab, ensure_ascii=False, indent=0)
    (out / "vocab.json").write_text(text, encoding="utf-8")

    meta = {
        "vocab_size": len(vocab),
        "requested": args.vocab_size,
        "auto_expand": args.auto_expand,
        "chars_total": total,
        "chars_distinct": distinct,
        "coverage": round(1 - unk, 6),
        "unk_ratio": round(unk, 6),
        "vocab_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
        "special_ids": SPECIALS,
        "top10": [ch for ch, _ in items[:10]],
        "shards": [p.name for p in shards],
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(f"[done] vocab={len(vocab)}  UNK={unk*100:.3f}%  覆盖={((1-unk)*100):.2f}%")
    print(f"      C 端 VOCAB_SIZE 必须设为 {len(vocab)}")
    if unk > args.max_unk:
        print("      [警告] UNK 仍偏高，建议继续扩表或补充语料")


if __name__ == "__main__":
    main()
