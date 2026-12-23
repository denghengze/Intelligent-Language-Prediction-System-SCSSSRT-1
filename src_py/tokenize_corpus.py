# -*- coding: utf-8 -*-
"""用冻结的词表把清洗分片编码成 uint16 token 分片（1:1 对应，可断点续跑）。

规则：
- 只读 vocab.json，绝不新增条目；词表外的字一律写成 <unk>=3；
- 每个 part-XXXXX.txt 对应 tokens-XXXXX.bin，避免输出跨文件导致续跑困难；
- index.json 记录每片 token 数、UNK 数、词表 sha1；
- UNK 比例超过 --max-unk 时发出警告（数据或词表需要调整）。

用法：
    python tokenize_corpus.py --input data/fineweb_clean --vocab data/fineweb_vocab \
        --out data/fineweb_tokens --max-unk 0.01
"""
import argparse
import array
import hashlib
import json
from pathlib import Path

UNK = 3
FLUSH_TOKENS = 8_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--vocab", required=True, help="vocab.json 所在目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-unk", type=float, default=0.01)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-concat", action="store_true",
                    help="默认额外生成单文件 tokens.bin，方便现有 train.py 直接使用")
    args = ap.parse_args()

    in_dir = Path(args.input)
    vdir = Path(args.vocab)
    vocab_path = vdir / "vocab.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8")) \
        if (vdir / "meta.json").exists() else {}
    vsha = hashlib.sha1(vocab_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if meta.get("vocab_sha1") and meta["vocab_sha1"] != vsha:
        raise SystemExit("vocab.json 与 meta.json 的 sha1 不一致，可能被改过")
    print(f"[vocab] size={len(vocab)} sha1={vsha[:12]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    index = {"vocab_sha1": vsha, "vocab_size": len(vocab), "shards": []}
    done = set()
    if index_path.exists() and not args.no_resume:
        old = json.loads(index_path.read_text(encoding="utf-8"))
        if old.get("vocab_sha1") == vsha:
            index = old
            done = {s["file"] for s in index["shards"]}
            print(f"[resume] 已完成 {len(done)} 片")
        else:
            print("[resume] 词表已变，忽略旧索引，全部重来")

    sources = sorted(in_dir.glob("part-*.txt"))
    if not sources:
        raise SystemExit(f"没有找到清洗分片: {in_dir}/part-*.txt")

    total_tokens = sum(s["tokens"] for s in index["shards"])
    total_unk = sum(s["unk"] for s in index["shards"])

    for src in sources:
        name = "tokens-" + src.stem.split("-")[-1] + ".bin"
        if name in done and (out / name).exists():
            continue
        buf = array.array("H")
        n_tok = n_unk = 0
        (out / name).write_bytes(b"")          # 从头开始，避免残留半片
        with open(src, encoding="utf-8", errors="ignore") as f:
            for line in f:
                for ch in line:
                    tid = vocab.get(ch)
                    if tid is None:
                        tid = UNK
                        n_unk += 1
                    buf.append(tid)
                n_tok += len(line)
                if len(buf) >= FLUSH_TOKENS:
                    with open(out / name, "ab") as fo:
                        buf.tofile(fo)
                    buf = array.array("H")
        if buf:
            with open(out / name, "ab") as fo:
                buf.tofile(fo)

        index["shards"] = [s for s in index["shards"] if s["file"] != name]
        index["shards"].append({"file": name, "src": src.name, "tokens": n_tok, "unk": n_unk})
        total_tokens += n_tok
        total_unk += n_unk
        index["total_tokens"] = total_tokens
        index["total_unk"] = total_unk
        index["unk_ratio"] = total_unk / max(1, total_tokens)
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[tok] {name}: {n_tok:,} tokens, UNK {n_unk:,} ({n_unk/max(1,n_tok)*100:.3f}%)")

    unk_ratio = total_unk / max(1, total_tokens)
    print(f"[done] {len(index['shards'])} 片，{total_tokens:,} tokens，"
          f"UNK {unk_ratio*100:.3f}%")

    # 让现有 train.py 可以直接把 --data-dir 指向这里
    import shutil
    shutil.copyfile(vocab_path, out / "vocab.json")
    (out / "meta.json").write_text(json.dumps({
        "vocab_size": len(vocab),
        "n_tokens": total_tokens,
        "seq_len": 256,
        "unk_ratio": round(unk_ratio, 6),
        "vocab_sha1": vsha,
        "shards": [s["file"] for s in index["shards"]],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_concat:
        concat = out / "tokens.bin"
        with open(concat, "wb") as fo:
            for s in index["shards"]:
                with open(out / s["file"], "rb") as fi:
                    shutil.copyfileobj(fi, fo, 1 << 20)
        print(f"[concat] {concat}  {concat.stat().st_size/1e9:.2f} GB")
    if unk_ratio > args.max_unk:
        print(f"[警告] UNK 比例 {unk_ratio*100:.2f}% 超过 {args.max_unk*100:.1f}%，"
              f"建议重建词表（build_vocab.py --auto-expand）后重新 tokenize")


if __name__ == "__main__":
    main()
