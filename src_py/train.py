# -*- coding: utf-8 -*-
"""训练：验证集、AMP、梯度累积、cosine、断点续训、采样日志。

示例：
    python train.py --preset tiny --max-steps 300 --batch-size 8 --grad-accum 1
    python train.py --preset base --batch-size 4 --grad-accum 16 --max-steps 20000
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

import config
from data import TokenData
from model import build

torch.set_float32_matmul_precision("high")


def get_lr(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    ratio = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    ratio = min(1.0, ratio)
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) *
                      0.5 * (1 + math.cos(math.pi * ratio)))


@torch.no_grad()
def evaluate(model, data, args):
    model.eval()
    total = 0.0
    for _ in range(args.eval_batches):
        x, y = data.get_batch("val", args.batch_size, args.device)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / args.eval_batches


@torch.no_grad()
def sample_text(model, vocab, prompt="我", n=40, device="cuda"):
    inv = {v: k for k, v in vocab.items()}
    ids = [vocab.get(ch, config.UNK) for ch in prompt]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=n, temperature=0.8, top_k=40,
                         forbid=(config.PAD, config.BOS, config.EOS, config.UNK))
    return prompt + "".join(inv.get(int(i), "?") for i in out[0, len(ids):].tolist())


def save_ckpt(path, model, opt, step, args, vocab_size, best_val=None):
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "preset": args.preset,
        "vocab_size": vocab_size,
        "seq_len": args.seq_len,
        "args": vars(args),
        "best_val": best_val,
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="tiny", choices=list(config.PRESETS))
    ap.add_argument("--data-dir", default=str(config.TOKENS_DIR))
    ap.add_argument("--ckpt-dir", default=str(config.CKPT_DIR))
    ap.add_argument("--resume", default="")
    ap.add_argument("--run-name", default="", help="输出目录名；默认用 preset 名")
    ap.add_argument("--seq-len", type=int, default=config.SEQ_LEN)
    ap.add_argument("--batch-size", type=int, default=config.TRAIN["batch_size"])
    ap.add_argument("--grad-accum", type=int, default=config.TRAIN["grad_accum"])
    ap.add_argument("--lr", type=float, default=config.TRAIN["lr"])
    ap.add_argument("--min-lr-ratio", type=float, default=config.TRAIN["min_lr_ratio"])
    ap.add_argument("--warmup", type=int, default=config.TRAIN["warmup"])
    ap.add_argument("--weight-decay", type=float, default=config.TRAIN["weight_decay"])
    ap.add_argument("--grad-clip", type=float, default=config.TRAIN["grad_clip"])
    ap.add_argument("--max-steps", type=int, default=config.TRAIN["max_steps"])
    ap.add_argument("--eval-interval", type=int, default=config.TRAIN["eval_interval"])
    ap.add_argument("--eval-batches", type=int, default=config.TRAIN["eval_batches"])
    ap.add_argument("--log-interval", type=int, default=config.TRAIN["log_interval"])
    ap.add_argument("--ckpt-interval", type=int, default=config.TRAIN["ckpt_interval"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt_dir) / (args.run_name or args.preset)
    data_dir = Path(args.data_dir)
    for _name in ("tokens.bin", "vocab.json", "meta.json"):
        if not (data_dir / _name).exists():
            raise SystemExit(f"缺少 {data_dir / _name}，请先运行 python prepare_data.py")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint 目录: {ckpt_dir}")
    vocab = json.load(open(data_dir / "vocab.json", encoding="utf-8"))
    meta = json.load(open(data_dir / "meta.json", encoding="utf-8"))
    vocab_size = meta["vocab_size"]
    print(f"vocab={vocab_size}  tokens={meta['n_tokens']:,}  preset={args.preset}")

    torch.manual_seed(1337)
    data = TokenData(data_dir, args.seq_len)
    model = build(config.PRESETS[args.preset], vocab_size, args.seq_len,
                  config.DROPOUT).to(args.device)
    print(f"参数量（含共享输出层）: {model.num_params() / 1e6:.2f}M")

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=(args.device == "cuda"))
    use_bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.device == "cuda" and not use_bf16))
    print(f"device={args.device} amp={'bf16' if use_bf16 else ('fp16' if args.device=='cuda' else 'off')}")

    start_step = 0
    best_val = float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"] + 1
        best_val = ck.get("best_val", best_val)
        print(f"从 {args.resume} 恢复，step={start_step}")

    model.train()
    t0 = time.time()
    tokens_seen = 0
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            x, y = data.get_batch("train", args.batch_size, args.device)
            tokens_seen += x.numel()
            with torch.autocast(device_type=args.device, dtype=amp_dtype,
                                enabled=(args.device == "cuda")):
                _, loss = model(x, y)
            loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        if args.grad_clip > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()

        if step % args.log_interval == 0:
            dt = time.time() - t0
            print(f"step {step:6d} | loss {loss_sum:.4f} | lr {lr:.2e} | "
                  f"{tokens_seen / dt:,.0f} tok/s", flush=True)

        if step % args.eval_interval == 0 and step > 0:
            val = evaluate(model, data, args)
            print(f"  [eval] step {step} val {val:.4f} ppl {math.exp(min(val, 20)):.1f}")
            print("  [sample] " + sample_text(model, vocab, device=args.device))
            if val < best_val:
                best_val = val
                save_ckpt(ckpt_dir / "best.pt", model, opt, step, args, vocab_size, best_val)
                print(f"  [save] best.pt (val {val:.4f})")

        if step % args.ckpt_interval == 0 and step > 0:
            save_ckpt(ckpt_dir / "last.pt", model, opt, step, args, vocab_size, best_val)

    save_ckpt(ckpt_dir / "last.pt", model, opt, args.max_steps - 1, args, vocab_size, best_val)
    print("训练完成")


if __name__ == "__main__":
    main()
