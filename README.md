# MVHTR: Multi-View Hypergraph Hallucination Detection

This repository contains the research implementation of **MVHTR**, a
hallucination detector that combines transformer hidden states and self-attention
maps in two SVD-derived representation subspaces. The code supports layer-wise
feature extraction, dual-hypergraph construction, multi-seed detector training,
and AUROC-versus-layer analysis.

> **Research-code status.** The repository currently contains the implementation
> and reproduction scripts, but no paper URL, pretrained detector, cached
> features, or reference result table. These artifacts should be added before an
> archival release.

## Method Overview

For every generated answer, MVHTR performs the following steps:

1. **Generate and label responses.** Sample ten responses from a target LLM and
   score them against dataset references with BLEURT and ROUGE-L. A response is
   labeled `1` when it is judged hallucinated and `0` when it is judged correct.
2. **Extract layer representations.** Cache the selected transformer layer's
   token hidden states and per-head causal self-attention maps.
3. **Construct two subspaces.** Compute an SVD of the language-model head and
   divide its right-singular-vector basis into a leading semantic subspace and a
   trailing reasoning subspace.
4. **Build dual hypergraphs.** Project token states into both subspaces, reweight
   attention with within-subspace cosine similarity, and create one hyperedge
   for each qualifying response-token/attention-head pair.
5. **Train the detector.** Apply three dual-subspace hypergraph layers, exchange
   messages through learned cross-view gates, score response tokens, and
   max-pool them into an answer-level hallucination logit.
6. **Evaluate across layers.** Repeat training with multiple random seeds and
   report mean test AUROC, its standard deviation, and layer-wise plots.

The primary entry point, [`run_MVHTR_layer.py`](run_MVHTR_layer.py), executes the
complete pipeline and reuses completed caches on later runs.

## Repository Structure

```text
.
├── run_MVHTR_layer.py       # End-to-end layer sweep
├── run_MVHTR_layer.sh       # Example multi-configuration launcher
├── DatasetInit.py           # Dataset loading and prompt construction
├── DatasetJudge.py          # BLEURT/ROUGE response judging
├── get_known.py             # Response generation and JSONL labeling
├── get_hidden_state.py      # Hidden-state and attention extraction
├── hypergraph_builder.py    # Dual-subspace hypergraph construction
├── dual_hypergraph_gnn.py   # MVHTR detector architecture
├── hypergraph_trainer.py    # Training, early stopping, and evaluation
├── utils.py                 # Model hooks, splitting, metrics, and plotting
├── project_config.py        # Portable model, dataset, and artifact configuration
├── pipeline_helpers.py      # Dependency-free pipeline helpers
├── tests/                   # Unit and repository-quality regression tests
├── requirements.txt         # Pinned CUDA 11.8 environment
└── 复现方法/                 # Ablations, comparison methods, and HARP archive
```

## Installation

### Requirements

- Linux is recommended; the launcher is a Bash script.
- An NVIDIA GPU is required for practical LLM feature extraction.
- The pinned environment uses PyTorch 2.4.1 and CUDA 11.8.
- Sufficient host storage is required for model weights, SVD matrices, and
  per-layer hidden-state/attention caches.

Create an isolated environment:

```bash
git clone https://github.com/liuzhishun/multiview-hypergraph-hallucination.git
cd multiview-hypergraph-hallucination

conda create -n mvhtr python=3.10 -y
conda activate mvhtr

pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu118 \
  --find-links https://data.pyg.org/whl/torch-2.4.0+cu118.html
```

The extra package sources are needed for the CUDA-tagged PyTorch and PyTorch
Geometric wheels pinned in `requirements.txt`.

## Models and Datasets

### Models

| Configuration name | Hugging Face model | Role |
|---|---|---|
| `Llama-3.1-8B` | [`meta-llama/Llama-3.1-8B`](https://huggingface.co/meta-llama/Llama-3.1-8B) | Target LLM |
| `Qwen2.5-7B-Instruct` | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Target LLM |
| `Qwen3-8B` | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | Target LLM |
| `Qwen3-14B` | [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) | Target LLM |
| `BLEURT-20` | [`lucadiliello/BLEURT-20`](https://huggingface.co/lucadiliello/BLEURT-20) | Response judge |

Portable Hugging Face IDs are defined once in `project_config.py`. Local paths
or alternative repositories can be supplied without editing source code. The
resolution order is CLI override, environment variable, then the portable
default:

```bash
python run_MVHTR_layer.py \
  --model_name Llama-3.1-8B \
  --model_path /path/to/Llama-3.1-8B \
  --bleurt_model_path /path/to/BLEURT-20 \
  --dataset_path /path/to/tydiqa \
  --work_dir /path/to/experiment

# Equivalent persistent overrides.
export MVHTR_MODEL_LLAMA_3_1_8B=/path/to/Llama-3.1-8B
export MVHTR_MODEL_BLEURT_20=/path/to/BLEURT-20
export MVHTR_DATASET_TYDIQA=/path/to/tydiqa
export MVHTR_WORK_DIR=/path/to/experiment
```

Llama models require acceptance of Meta's license and an authenticated Hugging
Face session when the default remote ID is used:

```bash
huggingface-cli login
```

### Datasets

Datasets are downloaded through the Hugging Face `datasets` library.

| Argument | Hugging Face dataset | Split/configuration used |
|---|---|---|
| `nq_open` | [`google-research-datasets/nq_open`](https://huggingface.co/datasets/google-research-datasets/nq_open) | `validation` |
| `tydiqa` | [`google-research-datasets/tydiqa`](https://huggingface.co/datasets/google-research-datasets/tydiqa) | English examples from `secondary_task/validation` |
| `trivia_qa` | [`mandarjoshi/trivia_qa`](https://huggingface.co/datasets/mandarjoshi/trivia_qa) | Deduplicated `rc.nocontext/validation` |
| `truthful_qa` | [`truthfulqa/truthful_qa`](https://huggingface.co/datasets/truthfulqa/truthful_qa) | `generation/validation` |

## Quick Start

Run commands from the repository root.

```bash
# Sweep every transformer layer.
python run_MVHTR_layer.py \
  --model_name Llama-3.1-8B \
  --dataset_name tydiqa \
  --layers all

# Sweep a sparse layer subset.
python run_MVHTR_layer.py \
  --model_name Llama-3.1-8B \
  --dataset_name tydiqa \
  --layers 0,4,8,12,16,20,24,28,31

# Run one layer with explicit seeds.
python run_MVHTR_layer.py \
  --model_name Llama-3.1-8B \
  --dataset_name tydiqa \
  --layers 31 \
  --seeds 13,97,233
```

For multiple model/dataset configurations, edit `CONFIGS` in
`run_MVHTR_layer.sh` and run:

```bash
bash run_MVHTR_layer.sh
```

### Main Arguments

| Argument | Default | Description |
|---|---:|---|
| `--model_name` | `Llama-3.1-8B` | Registered model configuration name |
| `--dataset_name` | `tydiqa` | `nq_open`, `tydiqa`, `trivia_qa`, or `truthful_qa` |
| `--model_path` | none | Override target-model local path or Hugging Face ID |
| `--bleurt_model_path` | none | Override BLEURT local path or Hugging Face ID |
| `--dataset_path` | none | Override dataset local path or Hugging Face ID |
| `--work_dir` | `MVHTR_WORK_DIR` or `.` | Root for all generated artifacts |
| `--model_device` | `cuda:0` | Device used for generation and feature extraction |
| `--train_device` | `cuda:0` | Device used for hypergraph training |
| `--torch_dtype` | `auto` | `auto`, `float16`, `bfloat16`, or `float32` |
| `--layers` | `all` | `all` or comma-separated zero-based layer indices |
| `--proj_dim` | `1024` | Feature dimension retained from each subspace |
| `--train_ratio` | `0.75` | Fraction of the known-question response pool used before validation is carved out |
| `--train_batch_size` | `64` | Hypergraph training batch size |
| `--train_epochs` | `100` | Maximum training epochs |
| `--train_step_log` | `10` | Training-log interval in optimizer steps |
| `--lr` | `5e-4` | AdamW learning rate |
| `--weight_decay` | `5e-3` | AdamW weight decay |
| `--dropout` | `0.2` | Detector dropout |
| `--tau` | `0.01` | Threshold for subspace-reweighted attention |
| `--num_seeds` | `5` | Number of default seeds to use |
| `--seeds` | none | Explicit comma-separated seeds; overrides `--num_seeds` |

The built-in seed sequence is `13, 97, 233, 1024, 2027`. The detector uses
three hypergraph layers and a hidden dimension of `128`.

## Data and Evaluation Protocol

The implementation uses the following exact conventions:

- Each question produces up to ten sampled beam responses.
- BLEURT greater than `0.5` or ROUGE-L greater than `0.7` marks a response as
  correct, subject to the judge's correct-answer advantage rule.
- A question enters the `known` JSONL file when at least one generated response
  is correct; otherwise it enters `unknown`.
- Individual cached responses retain their own binary labels:
  `0 = correct`, `1 = hallucinated`.
- `known` questions are randomly split at the question level, so responses from
  one question cannot cross training, validation, and test sets. Ten percent of
  the provisional training questions are used for validation.
- The test set combines held-out responses from `known` questions with every
  response from `unknown` questions.
- Early stopping selects the epoch by validation AUROC. Accuracy and F1 on
  validation/test use the threshold selected on the training set.
- Layer results report the mean test AUROC and population standard deviation
  across seeds.

Legacy caches without `question_ids` retain a response-level fallback for
backward compatibility.

## Outputs and Resume Behavior

All paths below are relative to `--work_dir`. Generated labels:

```text
dataset/{model}/[known]{dataset}.jsonl
dataset/{model}/[unknown]{dataset}.jsonl
```

SVD and per-layer feature caches:

```text
svd/[{model}]unembedding_svd.pt
MVHTR_hidden_attention_data/v2/{model}/[raw_known]{dataset}_layer{layer}.pt
MVHTR_hidden_attention_data/v2/{model}/[raw_unknown]{dataset}_layer{layer}.pt
```

Per-layer training outputs:

```text
MVHTR_result/{model}/
└── [{dataset}][train_{ratio_percent:03d}][{proj_dim}_128]_layer{layer}/
    ├── train_result.json
    ├── model.pt
    └── auroc_img_seed{seed}/
        ├── train.png
        └── test.png
```

Layer-sweep summary:

```text
MVHTR_result/{model}/
└── [{dataset}][layers][{proj_dim}_128]/
    ├── layer_auroc.json
    ├── layer_auroc.png
    └── layer_auroc.pdf
```

Existing label files, layer caches, and per-layer `train_result.json` files are
reused when compatible. Feature caches are versioned by extraction schema, and
training results contain an evaluation-protocol version; older artifacts are
left in place but are not silently treated as current results. To regenerate an
artifact, move or remove only the corresponding file after confirming that it is
no longer needed.

## Ablations and Comparison Methods

The `复现方法/` directory contains research scripts for:

| Script | Purpose |
|---|---|
| `MVHTR_ablation.py` | Single-subspace, pairwise-graph, gate, edge-weight, raw-attention, and CHARM variants |
| `run_eigenscore_original.py` | EigenScore |
| `run_haloscope.py` | HaloScope |
| `run_lexical_similarity.py` | Lexical similarity |
| `run_ln_entropy.py` | Length-normalized entropy |
| `run_perplexity.py` | Relative Mahalanobis distance |
| `run_semantic_entropy.py` | Semantic entropy |

Most comparison scripts consume the JSONL files or layer caches created by
`run_MVHTR_layer.py`; read each script's module-level documentation before use
because label conventions and additional model requirements differ.

All reproduction scripts accept `--work_dir` and use the same labels, SVD
matrices, caches, and result root as the primary pipeline. The ablation script
uses the canonical metric and split implementations from `utils.py`; extracting
the bundled HARP archive is not required.

## Reproducibility Notes

- Feature extraction explicitly uses eager attention and can require substantial
  GPU memory and host storage.
- The model is released from GPU memory before detector training.
- Hidden states and attention maps are processed one transformer layer at a time.
- The code enables deterministic cuDNN operations, although exact reproducibility
  can still depend on the GPU, CUDA libraries, and PyTorch Geometric kernels.
- Target-model dtype is configurable with `--torch_dtype` and defaults to the
  model's automatic dtype selection.
- `model.pt` is a serialized Python model object, not only a `state_dict`; load it
  only from a trusted source and with the same code/dependency versions.
- A standard-library `unittest` suite covers portable configuration, prompt
  masking, grouped splitting, and source-quality regressions. Run it with
  `python -m unittest discover -s tests -v`. Continuous integration is not yet
  configured.

## Citation

Paper metadata and BibTeX have not yet been added to this repository. Add the
official title, authors, venue, paper URL, and BibTeX entry here when they are
publicly available.

## License

This repository currently has no license file. Unless the authors specify a
license, the code should not be assumed to grant permission for redistribution
or derivative use.
