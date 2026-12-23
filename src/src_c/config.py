from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent 
C_DIR = BASE_DIR / "src_c"
DATA_DIR = BASE_DIR / "data"
VOCAB_DIR = DATA_DIR / "vocab_novel"
TOKENS_DIR = DATA_DIR / "tokens_novel"
CKPT_DIR = BASE_DIR / "checkpoints"

SEQ_LEN = 256
DROPOUT = 0.1


PAD, BOS, EOS, UNK = 0, 1, 2, 3
TARGET_VOCAB = 6000

PRESETS = {
    "tiny":  dict(d_model=128, n_layers=2,  n_heads=4,  d_ff=512),
    "small": dict(d_model=256, n_layers=8,  n_heads=8,  d_ff=1024),
    "mid":   dict(d_model=320, n_layers=7,  n_heads=5,  d_ff=1280),
    "base":  dict(d_model=768, n_layers=14, n_heads=12, d_ff=3072),
}

TRAIN = dict(
    batch_size=32,        # 5090 32G，10M 模型可到 32；OOM 降到 16
    grad_accum=4,         # 有效 batch = 32*4*256 = 32768 token/步
    lr=1e-3,              # 10M 模型 + 大 batch，可到 1e-3；不稳降 8e-4
    min_lr_ratio=0.1,
    warmup=500,
    weight_decay=0.1,
    grad_clip=1.0,
    max_steps=37400,      # 2 epoch；1 epoch 约 18700
    eval_interval=500,
    eval_batches=20,
    log_interval=50,
    ckpt_interval=500,
)


def params_count(vocab_size, d_model, n_layers, d_ff, seq_len=SEQ_LEN):
    emb = vocab_size * d_model + seq_len * d_model
    per_layer = (2 * d_model                      # LN1
                 + 3 * d_model * d_model          # QKV
                 + d_model * d_model              # Wo
                 + 2 * d_model                    # LN2
                 + d_model * d_ff + d_ff          # W1, b1
                 + d_ff * d_model + d_model)      # W2, b2
    return emb + n_layers * per_layer + 2 * d_model + vocab_size * d_model
