# run_dshg_layer.py

在指定的 transformer 层上训练 DSHG,绘制 AUROC-vs-layer 曲线。
是 `run_dshg.py` 的多层扫描版本。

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
python run_dshg_layer.py --model_name Llama-3.1-8B --dataset_name tydiqa --layers all

# 指定子集(推荐,更快)
python run_dshg_layer.py --layers 0,4,8,12,16,20,24,28,31

# 单层
python run_dshg_layer.py --layers 31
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
| `--lr` | 5e-4 | |
| `--weight_decay` | 5e-3 | |
| `--dropout` | 0.2 | |
| `--tau` | 0.01 | 注意力边阈值 |
| `--num_seeds` | 5 | 多种子数量 |
| `--seeds` | None | 显式指定(如 `13,42,2024`),覆盖 `--num_seeds` |

## 输出

```
./dshg_result/{model}/[{ds}][...)_layer{idx}/     # 每层训练结果 + 模型
./dshg_result/{model}/[{ds}][layers][...]/        # 汇总 + layer_auroc.png/pdf
```

中断后重跑同一命令会自动跳过已完成的层。
