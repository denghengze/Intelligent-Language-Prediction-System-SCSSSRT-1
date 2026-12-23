# -*- coding: utf-8 -*-
"""从 HuggingFace 下载 OpenCSG Fineweb-Edu-Chinese 的指定分数段，按“均匀抽样分片”控制体积。

为什么不是 snapshot_download 全量：
- 4-5 分全量约 70 GB（约 23B 汉字），你只需要约 5B token；
- 直接按文件名均匀间隔抽取 parquet 分片，能覆盖不同来源，避免只拿到前几个同源分片。

用法：
    # 看有哪些分片、总大小
    python download_fineweb.py --list

    # 抽约 16 GB（≈5B 汉字），下载到 data/fineweb_raw
    python download_fineweb.py --target-gb 16 --out data/fineweb_raw

    # 国内网络可先设置镜像
    set HF_ENDPOINT=https://hf-mirror.com
"""
import argparse
import os
import sys
from pathlib import Path

REPO = "opencsg/Fineweb-Edu-Chinese-V2.1"
SUBSET = "data/4-5"


def human(n):
    return f"{n/1e9:.1f} GB" if n >= 1e9 else f"{n/1e6:.0f} MB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--subset", default=SUBSET, help="4-5 / 3-4 / 2-3 对应的目录")
    ap.add_argument("--out", default="data/fineweb_raw")
    ap.add_argument("--target-gb", type=float, default=16.0)
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", ""))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        sys.exit("缺少 huggingface_hub，请先 pip install huggingface_hub")

    api = HfApi(endpoint=args.endpoint or None)
    print(f"[list] {args.repo} / {args.subset}")
    try:
        entries = list(api.list_repo_tree(args.repo, path_in_repo=args.subset,
                                          repo_type="dataset", recursive=True))
    except Exception as e:
        print(f"[warn] 列目录失败（{e}），改为递归根目录过滤")
        entries = [x for x in api.list_repo_tree(args.repo, repo_type="dataset", recursive=True)
                   if args.subset.split("/")[-1] in getattr(x, "path", "")]

    files = [x for x in entries
             if getattr(x, "path", "").endswith(".parquet") and getattr(x, "size", 0)]
    files.sort(key=lambda x: x.path)
    if not files:
        sys.exit("没有找到 parquet 文件，检查 --subset 或网络/镜像")

    total = sum(x.size for x in files)
    print(f"[list] {len(files)} 个 parquet，共 {human(total)}")
    if args.list:
        for x in files[:10]:
            print(f"  {x.path}  {human(x.size)}")
        if len(files) > 10:
            print(f"  ... 其余 {len(files)-10} 个")
        return

    target = int(args.target_gb * 1e9)
    if target >= total:
        chosen = files
    else:
        # 均匀间隔抽样，覆盖整个数据集
        n = max(1, int(len(files) * target / total))
        step = len(files) / n
        chosen = [files[min(len(files) - 1, int(i * step))] for i in range(n)]
        # 去重后按目标体积截断
        seen, picked, acc = set(), [], 0
        for x in chosen:
            if x.path in seen:
                continue
            seen.add(x.path)
            picked.append(x)
            acc += x.size
            if acc >= target:
                break
        chosen = picked
    acc = sum(x.size for x in chosen)
    print(f"[plan] 选中 {len(chosen)} 个分片，约 {human(acc)}")
    for x in chosen[:5]:
        print(f"  {x.path}  {human(x.size)}")
    if args.dry_run:
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = 0
    for i, x in enumerate(chosen, 1):
        print(f"[{i}/{len(chosen)}] {x.path} ({human(x.size)})", flush=True)
        try:
            hf_hub_download(args.repo, x.path, repo_type="dataset",
                            local_dir=str(out), resume_download=True,
                            endpoint=args.endpoint or None)
            ok += 1
        except Exception as e:
            print(f"  [失败] {e}")
    print(f"[done] 成功 {ok}/{len(chosen)}，目录 {out}")
    print("下一步：python clean_corpus.py --input", out, "--out data/fineweb_clean")


if __name__ == "__main__":
    main()
