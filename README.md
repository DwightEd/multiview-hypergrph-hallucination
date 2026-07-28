# run_MVHTR_layer.py

在指定的 transformer 层上训练 MVHTR,绘制 AUROC-vs-layer 曲线。

## 模型与数据集

模型和数据集均来自 [Hugging Face](https://huggingface.co/)。

### 模型(待评测的 LLM + 评判模型)

| Models | Hugging Face ID | 来源 |
|---|---|---|
| `Llama-3.1-8B` | [`meta-llama/Llama-3.1-8B`](https://huggingface.co/meta-llama/Llama-3.1-8B) | Meta |
| `Qwen2.5-7B-Instruct` | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 阿里云 Qwen 团队 |
| `Qwen3-8B` | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | 阿里云 Qwen 团队 |
| `Qwen3-14B` | [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) | 阿里云 Qwen 团队 |
| `BLEURT-20` | [`lucadiliello/BLEURT-20`](https://huggingface.co/lucadiliello/BLEURT-20) | `DatasetJudge` 评判模型 |

> 本地权重路径请在 `run_MVHTR_layer.py` 顶部的 `MODEL_PATH` 字典中配置。

### 数据集(QA 问答类)

| Datasets | Hugging Face ID | 来源 |
|---|---|---|
| `nq_open` | [`google-research-datasets/nq_open`](https://huggingface.co/datasets/google-research-datasets/nq_open) | Google Natural Questions |
| `tydiqa` | [`google-research-datasets/tydiqa`](https://huggingface.co/datasets/google-research-datasets/tydiqa) | Google TyDi QA |
| `trivia_qa` | [`mandarjoshi/trivia_qa`](https://huggingface.co/datasets/mandarjoshi/trivia_qa) | Mandar Joshi et al. |
| `truthful_qa` | [`truthfulqa/truthful_qa`](https://huggingface.co/datasets/truthfulqa/truthful_qa) | TruthfulQA |

## 依赖

所有依赖已在 `requirements.txt` 中,核心包:

- `torch`(CUDA)、`transformers`、`datasets` — LLM 加载与生成
- `torch_scatter` — dual hypergraph GNN 的 scatter 操作
- `bleurt-pytorch`、`rouge` — `DatasetJudge` 标注 known/unknown
- `numpy`、`scikit-learn`、`pandas` — 数据处理与 AUROC
- `matplotlib` — 绘制 layer_auroc 曲线
- `tqdm` — 进度条

安装:
```bash
pip install -r requirements.txt
```

## 用法

```bash
# 扫描所有层
python run_MVHTR_layer.py --model_name Llama-3.1-8B --dataset_name tydiqa --layers all

# 指定子集(推荐,更快)
python run_MVHTR_layer.py --layers 0,4,8,12,16,20,24,28,31

# 单层
python run_MVHTR_layer.py --layers 31
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model_name` | `Llama-3.1-8B` | 模型名 |
| `--dataset_name` | `tydiqa` | `nq_open` / `truthful_qa` / `tydiqa` / `trivia_qa` |
| `--layers` | `all` | `all` 或逗号分隔的层索引 |
| `--proj_dim` | 1024 | 子空间投影维度 |
| `--train_ratio` | 0.75 | 训练集占比 |
| `--train_batch_size` | 64 | |
| `--train_epochs` | 100 | |
| `--train_step_log` | 10 | 训练日志间隔(步) |
| `--lr` | 5e-4 | |
| `--weight_decay` | 5e-3 | |
| `--dropout` | 0.2 | |
| `--tau` | 0.01 | 注意力边阈值 |
| `--num_seeds` | 5 | 多种子数量 |
| `--seeds` | None | 显式指定(如 `13,42,2024`),覆盖 `--num_seeds` |

## 输出

目录名由 `--model_name`、`--dataset_name`、`--train_ratio`、`--proj_dim` 决定(`hidden_dim` 在代码中固定为 `128`):

```
# 每层训练目录
./MVHTR_result/{model}/[{ds}][train_{train_ratio*100:03d}][{proj_dim}_{hidden_dim}]_layer{idx}/
    ├── train_result.json        # 该层 train/val/test AUROC + 各 seed 详情
    ├── model.pt                 # 最佳 seed 的模型权重
    └── auroc_img_seed{seed}/    # 每个种子的训练曲线

# 汇总目录(所有层扫描完成后生成)
./MVHTR_result/{model}/[{ds}][layers][{proj_dim}_{hidden_dim}]/
    ├── layer_auroc.json         # 各层 AUROC 汇总
    └── layer_auroc.png / .pdf   # AUROC-vs-layer 曲线
```

默认参数示例(`Llama-3.1-8B` + `tydiqa`,`train_ratio=0.75`、`proj_dim=1024`):

```
./MVHTR_result/Llama-3.1-8B/[tydiqa][train_075][1024_128]_layer31/
./MVHTR_result/Llama-3.1-8B/[tydiqa][layers][1024_128]/
```

中断后重跑同一命令会自动跳过已完成的层(检测到 `train_result.json` 即跳过)。
