# src_py —— 字符级语言模型训练流水线（对接纯 C 推理）

从**原始中文文本**到 `weights.bin` + `vocab_dict.h` 的完整链路。
词表 5000（4 特殊符 + 4996 字符），注意力**不带 bias**，与 `src_c` 的实现逐项对齐。

## 0. 环境

```bash
conda activate mlm
pip install numpy
```

## 1. 目录

| 文件 | 作用 |
|---|---|
| `config.py` | 路径、预设、超参 |
| `prepare_data.py` | 清洗 → 词表 → `data/tokens.bin` |
| `data.py` | memmap + 随机 batch |
| `model.py` | 与 C 对齐的 Decoder-only 模型 |
| `train.py` | 训练/验证/AMP/续训/采样 |
| `export.py` | 按 `loader.c` 顺序写 `weights.bin` |
| `export_vocab.py` | 生成 `src_c/vocab_dict.h` |
| `verify_export.py` | 读回 bin 逐参数 + 前向比对 |
| `generate.py` | PyTorch 参考生成 |

## 2. 一次性准备（小语料）

> 5B 级语料请走 [DATA_README.md](DATA_README.md) 的 `clean_corpus.py → build_vocab.py → tokenize_corpus.py` 流程。

**先备份旧资产**（新词表会让旧权重失效）：

```powershell
cd src
mkdir backup_old
copy data\vocab.json        backup_old\
copy checkpoints\weights.bin backup_old\
copy checkpoints\model.pth   backup_old\
copy src_c\vocab_dict.h     backup_old\
```

然后：

```powershell
cd src_py
python prepare_data.py
```

产出 `data/tokens.bin`（约 73 MB / 3670 万 token）、`vocab.json`、`meta.json`。
旧词表会自动备份成 `vocab.json.bak`。

## 3. 训练

```powershell
# 冒烟测试
python train.py --preset tiny --max-steps 500 --batch-size 8 --grad-accum 1

# 100M（8G 显存）
python train.py --preset base --batch-size 2 --grad-accum 32 --max-steps 20000

# 可交互演示（约 7.7M）
python train.py --preset small --batch-size 16 --grad-accum 4
```

输出在 `checkpoints/<preset>/`（`best.pt`、`last.pt`）。
重复实验加 `--run-name base_v1`，不会覆盖上一份；续训用 `--resume checkpoints/base/base_v1/last.pt`。

## 4. 导出与校验

```powershell
python export.py --ckpt checkpoints\tiny\best.pt
python export_vocab.py
python verify_export.py --ckpt checkpoints\tiny\best.pt --seq-len 32
```

`export.py` 会把旧 `weights.bin` 备份成 `.bak`，并检查 checkpoint 与 `meta.json` 的词表是否一致。
`verify_export.py` 必须输出：

```
参数逐项比对：全部一致 ✓
numpy 前向 vs torch：max|Δ| < 1e-3 ✓
```

不过就别编译 C。

## 5. 接到 C 端

| 预设 | D_MODEL | N_HEADS | N_LAYERS | weights.bin | C 端速度 |
|---|---|---|---|---|---|
| tiny | 128 | 4 | 2 | 6.8 MB | 约 0.2 s/token |
| small | 256 | 8 | 8 | 35.7 MB | 约 2.4 s/token |
| base | 768 | 12 | 14 | 428.3 MB | 约 26 s/token（无 KV） |

`SEQ_LEN` 保持 256，`VOCAB_SIZE` 以导出为准（5000），`D_FF` 由 `D_MODEL*4` 自动得到。

编译（带 KV Cache 与惩罚）：

```powershell
cd ..\src_c
gcc -O2 matrix.c model.c loader.c kvcache.c main_kv.c -o mini.exe -lm
```

只跑基础版则把 `kvcache.c main_kv.c` 换成 `main.c`。**两个 main 不能同时编译。**

## 6. 重复训练会不会覆盖数据

| 文件 | 谁写 | 重复运行 |
|---|---|---|
| `data/tokens.bin`、`vocab.json`、`meta.json` | `prepare_data.py` | 覆盖；旧词表备份为 `.bak` |
| `checkpoints/<preset>/*.pt` | `train.py` | 覆盖同名预设；`--run-name` 可保留多份 |
| `checkpoints/weights.bin` | `export.py` | 覆盖，旧文件备份为 `.bak` |
| `src_c/vocab_dict.h` | `export_vocab.py` | 覆盖，旧文件备份为 `.bak` |

训练本身**只读数据、只写 checkpoint**，不会删数据。

## 7. 为什么 C 端不用改逻辑

- `model.py` 的注意力是 `Linear(bias=False)`，C 本来就不读注意力 bias；
- FFN / LayerNorm / 位置编码 / 权重共享 / `-1e9` 掩码全部与 C 一致；
- `export.py` 的写入顺序与 `loader.c` 逐行对应，`verify_export.py` 负责守住这条契约。

## 8. 常见问题

- **缺 `tokens.bin`**：先跑 `prepare_data.py`。
- **`词表不一致`**：checkpoint 和当前 `meta.json` 不是同一份数据，换回对应 ckpt 或重训。
- **词表 ID 变了**：新清洗会删空括号，`（`、`）`、`为`、`一`、`人`、`：`、`大`、`是` 这 8 个 ID 会变，旧权重不能继续用。
- **旧 `model.pth` 不能加载**：它带注意力 bias，新模型没有这两个 key。
- **OOM**：降 `--batch-size`、升 `--grad-accum`，有效 batch 不变。
