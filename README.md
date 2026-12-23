# Intelligent-Language-Prediction-System：SCSSSRT-1

这是一个从零训练的中文字符级语言模型项目，覆盖文本清洗、词表构建、Tokenizer 分词、Decoder-only Transformer 训练和权重导出。项目采用 Causal Transformer，使用字符级词表，以自回归方式进行训练。

## 当前仓库内容

| 路径 | 说明 |
|---|---|
| `src_py/` | Python 端的数据准备、训练、导出、校验和生成脚本 |
| `checkpoints/weights.bin` | 导出后的模型权重，约 50 MB |
| `data/vocab_novel/` | 词表文件：`vocab.json`、`vocab.tsv`、`meta.json` |
| `src_c/` | 训练端和推理端源代码 |

## 快速开始：Python 端

### 环境要求

- Python 3.10+
- NumPy、PyTorch
- 使用 `clean_corpus.py` 处理 parquet 语料时需要 PyArrow
- 使用 `download_fineweb.py` 下载语料时需要 `huggingface_hub`

```bash
pip install numpy torch
# 可选：处理 parquet 语料、下载 FineWeb 语料时再安装
pip install pyarrow huggingface_hub
```

### 1. 准备训练数据

小语料可以用 `prepare_data.py` 一步完成清洗、6000 字符词表和 token 编码：

```bash
python src/src_py/prepare_data.py --input your_corpus.txt --out-dir src/data/tokens_novel
```

输出目录会写入 `tokens.bin`、`vocab.json` 和 `meta.json`。如果语料不足 6000 个不同字符，脚本会发出警告。

具体参数可以用各脚本的 `--help` 查看，或见 [`src/src_py/README.md`](src/src_py/README.md)。当前主线数据为 519 本中文小说清洗后的 612,683,668 个 token。

### 2. 训练模型

```bash
python src/src_py/train.py --preset mid
```

`config.py` 默认 `max_steps=37400`，约等于 2 个 epoch；如果只训练 1 个 epoch，可以加 `--max-steps 18700`。显存不足时降低 `--batch-size`，同时提高 `--grad-accum`。

### 3. 导出权重

```bash
python src/src_py/export.py --ckpt src/checkpoints/mid/best.pt
python src/src_py/export_vocab.py
```

`export.py` 按 `src/src_c/loader.c` 的读取顺序生成 `src/checkpoints/weights.bin`，并检查 checkpoint 与 `src/data/tokens_novel/meta.json` 的词表是否一致；`export_vocab.py` 读取 `src/data/vocab_novel/vocab.json` 生成 `src/src_c/vocab_dict.h`。重新换语料或重训后，要确认 `data/vocab_novel` 和 `data/tokens_novel` 中的词表一致，否则 C 端的 id 会与权重错位。

可选校验：

```bash
python src/src_py/verify_export.py --ckpt src/checkpoints/mid/best.pt --bin src/checkpoints/weights.bin --seq-len 32
```

### 4. Python 端生成示例

```bash
python src/src_py/generate.py \
  --ckpt src/checkpoints/mid/best.pt \
  --data-dir src/data/tokens_novel \
  --prompt "人工智能"
```

## C 端构建与运行

C 端代码在 `src/src_c/`，其中 `main.c` 负责推理、`train_main.c` 负责训练、`tokenizer.c` 负责分词，三个入口各自有 main，必须分开编译：

```bash
cd src/src_c
gcc -O2 matrix.c model.c loader.c kvcache.c main.c -o mini.exe -lm
gcc -O2 train_main.c train.c backward.c optimizer.c sample.c matrix.c model.c loader.c -o train.exe -lm
gcc -O2 tokenizer.c -o tokenizer.exe
```

- 推理：运行 `mini.exe`，程序会列出 `../checkpoints` 下的 `.bin` 权重供选择，也可以直接传入权重路径；生成时使用 KV Cache、重复惩罚和温度采样。
- 分词：把待处理文本放到 `./finetune_data/raw/input.txt`，运行 `tokenizer.exe`，生成 `./finetune_data/clean/clean.txt` 和 `ids.txt`。
- 训练：运行 `train.exe`，它读取 `./finetune_data/clean/ids.txt`，训练结束后或按 Ctrl+C 时把权重保存到 `../checkpoints/weights_c_*.bin`。当前 C 端训练没有验证集评估和周期性 checkpoint，加载已有权重继续训练时优化器状态和 step 会重新开始。
- 当前 `src/src_c` 中的 `mini.exe`、`train.exe`、`tokenizer.exe` 是已编译产物；重新改源码后按上面的命令重编。

## 当前结果

- 训练数据：612,683,668 token（约 6.13 亿），词表 6000；
- 模型：10.6M 唯一参数，1 个 epoch，日志记录 18,650 / 18,700 步；
- 训练日志：374 条训练记录、37 次验证、27 次 `best.pt` 保存；
- 最好验证 loss：2.8987，perplexity 18.2（第 18,500 步）；
- 平均吞吐约 323,717 tok/s，按吞吐估算 1 个 epoch 约 31.5 分钟。


## 说明

- `weights.bin` 是与词表配套的导出权重；如果重新生成词表，旧权重需要同步重新训练或重新导出。
- 使用第三方语料时，请遵守原始数据的许可和使用要求。
