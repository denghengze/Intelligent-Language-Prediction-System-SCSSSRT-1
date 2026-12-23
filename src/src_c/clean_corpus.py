# -*- coding: utf-8 -*-
"""把原始语料（parquet / jsonl / txt）清洗成“一行一段”的 utf-8 文本分片。

清洗规则（面向中文教育/百科类网页文本）：
1. Unicode NFC，去 BOM/零宽字符/控制符/HTML 标签与实体；
2. 按空行切块，块内把软换行拼回段落；
3. 段落级过滤：
   - 长度 30–3000 字；
   - 汉字占比 >= 0.50（教育文本允许数字/英文，但主体必须是中文）；
   - ASCII 字母占比 <= 0.35（剔除英文为主的内容）；
   - 无 URL、代码块、LaTeX 公式、常见网页模板语；
   - 连续重复字符不超过 6 个；
4. 超长段落按 。！？； 切成 <= 1200 字；
5. 只保留 汉字 + 数字 + 常用中英文标点 + 空格 + 换行；
6. 段落级精确去重（blake2b-64）。

输出：out_dir/part-00000.txt ...，每个约 --shard-mb MB。
"""
import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

# ---------------- 字符集 ----------------
CJK_RANGES = (
    (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF),
    (0x3000, 0x303F),   # 中文标点
    (0xFF00, 0xFFEF),   # 全角
)
CN_PUNCT = set("，。！？、；：“”‘’（）《》〈〉—…·「」『』【】〔〕")
ASCII_KEEP = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                 "0123456789 .,!?;:'\"()-/%+=_")
KEEP_EXTRA = CN_PUNCT | ASCII_KEEP | {"\n"}

URL_RE = re.compile(r"https?://|www\.|\.com/|\.cn/|\.net/", re.I)
CODE_RE = re.compile(r"```|\\frac|\\begin\{|\\end\{|\\sum|\\int|\bdef\s+\w+\(|\bimport\s+\w+|\bprintf\s*\(|\bpublic\s+class\b")
BOILER_RE = re.compile(
    r"版权所有|ICP备|公安备案|扫码关注|关注微信公众号|点击登录|登录后查看|"
    r"上一篇|下一篇|相关阅读|免责声明|广告位|下载APP|打开APP"
)
SENT_END = "。！？；!?;"


_CJK_TABLE = bytearray(0x110000)
for _a, _b in CJK_RANGES:
    _CJK_TABLE[_a:_b + 1] = b"\x01" * (_b - _a + 1)


def is_cjk(ch: str) -> bool:
    return _CJK_TABLE[ord(ch)] == 1


def ascii_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


# 保留字符的正则（比逐字符 join 快一个数量级）
_KEEP_RE = re.compile(
    r"[^\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"
    r"\u3000-\u303f\uff00-\uffef"
    + re.escape("".join(sorted(ASCII_KEEP)))
    + r"]"
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b-\u200f\ufeff\u00ad\u0000-\u0008\u000b\u000c\u000e-\u001f]", "", text)
    text = re.sub(r"<[^>]{1,300}>", "", text)
    text = re.sub(r"&[a-zA-Z#0-9]{2,8};", "", text)
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def blocks(doc: str):
    """按空行切块；块内把软换行拼回段落。"""
    for block in re.split(r"\n\s*\n", doc):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        buf = lines[0]
        for ln in lines[1:]:
            if buf and buf[-1] in SENT_END:
                yield buf
                buf = ln
            else:
                sep = "" if (buf and ln and is_cjk(buf[-1]) and is_cjk(ln[0])) else " "
                buf = buf + sep + ln
        if buf:
            yield buf


def keep_para(p: str) -> bool:
    n = len(p)
    if n < 30 or n > 3000:
        return False
    cjk = latin = digits = 0
    for c in p:
        o = ord(c)
        if _CJK_TABLE[o]:
            cjk += 1
        elif ("a" <= c <= "z") or ("A" <= c <= "Z"):
            latin += 1
        elif "0" <= c <= "9":
            digits += 1
    if cjk / n < 0.50 or latin / n > 0.35:
        return False
    if URL_RE.search(p) or CODE_RE.search(p) or BOILER_RE.search(p):
        return False
    # 连续重复字符
    run = 1
    for i in range(1, n):
        run = run + 1 if p[i] == p[i - 1] else 1
        if run > 6:
            return False
    # 数字/符号占比过高（表格、榜单）
    if digits / n > 0.45:
        return False
    return True


def split_long(p: str, maxlen: int = 1200):
    while len(p) > maxlen:
        cut = max(p.rfind(s, 0, maxlen) for s in SENT_END)
        if cut < maxlen // 3:
            cut = maxlen - 1
        yield p[:cut + 1]
        p = p[cut + 1:]
    if p:
        yield p


def clean_paragraph(p: str) -> str:
    p = normalize(p)
    out = _KEEP_RE.sub("", p)
    out = re.sub(r" {2,}", " ", out).strip()
    return out


def iter_docs(path: Path, txt_mode: str):
    if path.suffix.lower() == ".parquet":
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        col = next((c for c in ("text", "content", "raw_content", "document") if c in names), names[0])
        for batch in pf.iter_batches(batch_size=2048, columns=[col]):
            for t in batch.column(0).to_pylist():
                if t:
                    yield t
    elif path.suffix.lower() in (".jsonl", ".json"):
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                t = obj.get("text") or obj.get("content")
                if t:
                    yield t
    else:
        with open(path, encoding="utf-8", errors="ignore") as f:
            if txt_mode == "lines":
                for line in f:
                    if line.strip():
                        yield line
            else:
                buf = []
                for line in f:
                    if line.strip():
                        buf.append(line.rstrip("\n"))
                    elif buf:
                        yield "\n".join(buf)
                        buf = []
                if buf:
                    yield "\n".join(buf)


class ShardWriter:
    def __init__(self, out_dir: Path, prefix: str, shard_mb: int):
        self.dir = out_dir
        self.prefix = prefix
        self.limit = shard_mb * 1024 * 1024
        self.idx = 0
        self.cur = None
        self.size = 0
        self.files = []

    def _open(self):
        p = self.dir / f"{self.prefix}-{self.idx:05d}.txt"
        self.cur = open(p, "w", encoding="utf-8", newline="\n")
        self.size = 0
        self.files.append(p)

    def write(self, line: str):
        data = line + "\n"
        b = len(data.encode("utf-8"))
        if self.cur is None:
            self._open()
        elif self.size + b > self.limit and self.size > 0:
            self.cur.close()
            self.idx += 1
            self._open()
        self.cur.write(data)
        self.size += b

    def close(self):
        if self.cur:
            self.cur.close()
            self.cur = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="文件或目录（递归 .parquet/.jsonl/.txt）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-mb", type=int, default=512)
    ap.add_argument("--txt-mode", choices=["blocks", "lines"], default="blocks")
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--limit-docs", type=int, default=0)
    args = ap.parse_args()

    in_path = Path(args.input)
    files = sorted(p for p in ([in_path] if in_path.is_file() else in_path.rglob("*"))
                   if p.suffix.lower() in (".parquet", ".jsonl", ".json", ".txt"))
    if not files:
        sys.exit(f"没有找到可处理的文件: {in_path}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    writer = ShardWriter(out, "part", args.shard_mb)
    seen = set()
    t0 = time.time()
    n_docs = n_blocks = n_keep = n_dup = 0
    n_chars = 0

    for fp in files:
        print(f"[clean] {fp} ({fp.stat().st_size/1e6:.1f} MB)")
        for doc in iter_docs(fp, args.txt_mode):
            n_docs += 1
            if args.limit_docs and n_docs > args.limit_docs:
                break
            for raw in blocks(doc):
                n_blocks += 1
                raw = normalize(raw)
                if not keep_para(raw):
                    continue
                for p in split_long(clean_paragraph(raw)):
                    if len(p) < 30:
                        continue
                    if not args.no_dedup:
                        h = hashlib.blake2b(p.encode("utf-8"), digest_size=8).digest()
                        if h in seen:
                            n_dup += 1
                            continue
                        seen.add(h)
                    writer.write(p)
                    n_keep += 1
                    n_chars += len(p)
            if n_docs % 20000 == 0:
                print(f"  docs={n_docs:,} keep={n_keep:,} chars={n_chars:,} "
                      f"dup={n_dup:,} {time.time()-t0:.0f}s", flush=True)
        if args.limit_docs and n_docs > args.limit_docs:
            break

    writer.close()
    meta = {
        "source": str(in_path),
        "files": len(files),
        "docs": n_docs,
        "blocks": n_blocks,
        "kept": n_keep,
        "dup_dropped": n_dup,
        "chars": n_chars,
        "shards": [str(p.name) for p in writer.files],
        "shard_mb": args.shard_mb,
        "rules": {
            "len": [30, 3000], "cjk_min": 0.50, "latin_max": 0.35,
            "digits_max": 0.45, "repeat_max": 6, "split_long": 1200,
        },
    }
    (out / "clean_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 保留 {n_keep:,} 段，{n_chars:,} 字，去重 {n_dup:,}，"
          f"{len(writer.files)} 个分片，{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
