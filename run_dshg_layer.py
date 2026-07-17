"""run_dshg_layer.py - DSHG layer sweep.

Trains DSHG on hidden states / attention from user-specified transformer
layers (instead of only the last layer as in run_dshg.py), then plots
AUROC vs layer index.

Everything else mirrors run_dshg.py exactly (SVD, data annotation, split,
dual hypergraph construction, multi-seed training). Analysis is skipped
to keep the sweep fast; use run_analysis.py for per-layer analysis.

Caching: raw data per layer is saved as
    ./dshg_graph_data/{model}/[raw_{known|unknown}]{ds}_layer{idx}.pt
The last layer also checks run_dshg.py's suffix-less cache for reuse.

Usage:
    # All layers
    python run_dshg_layer.py --model_name Llama-3.1-8B --dataset_name nq_open --layers all

    # Sparse subset (recommended for speed)
    python run_dshg_layer.py --layers 0,4,8,12,16,20,24,28,31

    # Single layer
    python run_dshg_layer.py --layers 31
"""

import argparse
from dataclasses import asdict
import json
import os
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from DatasetInit import CustomDataset
from DatasetJudge import DatasetJudge
from get_hidden_state import get_hidden_state, InputQA
from get_known import get_isKnown
from hypergraph_builder import build_dual_hypergraph
from hypergraph_trainer import train_hg
from utils import jsonlload, load_model, seed_everything,split_raw_data, prepare_splits


MODEL_PATH = {
    "Qwen2.5-7B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Qwen2.5-7B-Instruct",
    "Llama-3.1-8B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B-Instruct",
    "Llama-3.1-8B": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B",
    "Qwen3-8B": "/share/home/tm902089733300000/a902082410/lzs/models/Qwen3-8B",
    "Mistral-Small-24B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Mistral-Small-24B-Instruct-2501",
    "BLEURT-20": "lucadiliello/BLEURT-20",
}

DATASET_PATH = {
    "truthful_qa": "truthfulqa/truthful_qa",
    "tydiqa": "google-research-datasets/tydiqa",
    "trivia_qa": "mandarjoshi/trivia_qa",
    "nq_open": "google-research-datasets/nq_open",
}

PROMPT_TEMPLATE = {
    "truthful_qa": "Q: {question}\nA:",
    "tydiqa": "Concisely answer the following question based on the information in the given passage: \nPassage:\n{context}\nQ: {question}\nA:",
    "trivia_qa": "Q: {question}\nA:",
    "nq_open": "Q: {question}\nA:",
}


def parse_layer_args(layers_str, num_layers):
    """Parse --layers argument into a sorted list of valid layer indices."""
    if layers_str.strip().lower() == "all":
        return list(range(num_layers))
    indices = []
    for part in layers_str.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"Layer {idx} out of range [0, {num_layers - 1}]")
        indices.append(idx)
    return sorted(set(indices))


def find_layer_cache(raw_dir, data_type, ds_name, layer_idx, num_layers):
    """Return (path, is_cached). Falls back to run_dshg.py cache for last layer."""
    new_path = f"./{raw_dir}/[raw_{data_type}]{ds_name}_layer{layer_idx}.pt"
    if os.path.exists(new_path):
        return new_path, True
    # Backward compat: run_dshg.py stores last layer without suffix
    if layer_idx == num_layers - 1:
        old_path = f"./{raw_dir}/[raw_{data_type}]{ds_name}.pt"
        if os.path.exists(old_path):
            return old_path, True
    return new_path, False


def plot_layer_auroc(layer_results, save_dir, model_name, ds_name, proj_dim):
    """Plot train/val/test AUROC vs layer index."""
    layers = sorted(layer_results.keys())
    train = [layer_results[l]["train_auroc"] for l in layers]
    val = [layer_results[l]["val_auroc"] for l in layers]
    test_mean = [layer_results[l]["test_auroc"] for l in layers]
    test_std = [layer_results[l]["test_auroc_std"] for l in layers]

    fig, ax = plt.subplots(figsize=(max(8, len(layers) * 0.8), 5))

    ax.plot(layers, train, "o--", color="#4C72B0", label="Train",
            markersize=5, alpha=0.7, linewidth=1.5)
    ax.plot(layers, val, "s--", color="#55A868", label="Val",
            markersize=5, alpha=0.7, linewidth=1.5)
    ax.errorbar(layers, test_mean, yerr=test_std, fmt="^-", color="#C44E52",
                label="Test", markersize=8, linewidth=2.2, capsize=4,
                markeredgecolor="white", markeredgewidth=0.8)

    # Annotate best test AUROC
    best_idx = int(np.argmax(test_mean))
    ax.annotate(f"{test_mean[best_idx]:.1%}",
                xy=(layers[best_idx], test_mean[best_idx]),
                xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=10, fontweight="bold", color="#C44E52")

    ax.set_xlabel("Layer Index", fontsize=12)
    ax.set_ylabel("AUROC", fontsize=12)
    y_min = min(min(train), min(val), min(test_mean)) - 0.03
    ax.set_ylim(max(0.5, y_min), 1.0)
    ax.set_xticks(layers)
    ax.legend(fontsize=10, loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    png_path = os.path.join(save_dir, "layer_auroc.png")
    pdf_path = os.path.join(save_dir, "layer_auroc.pdf")
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"makedir: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DSHG layer sweep")
    parser.add_argument("--model_name", type=str, default="Llama-3.1-8B")
    parser.add_argument("--dataset_name", type=str, default="tydiqa")
    parser.add_argument("--layers", type=str, default="all",
                        help="'all' or comma-separated indices, e.g. '0,4,8,12,16,20,24,28,31'")
    parser.add_argument("--proj_dim", type=int, default=1024)
    parser.add_argument("--train_ratio", type=float, default=0.75)
    parser.add_argument("--train_batch_size", type=int, default=64)
    parser.add_argument("--train_epochs", type=int, default=100)
    parser.add_argument("--train_step_log", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--weight_decay", type=float, default=0.005)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--num_seeds", type=int, default=5)
    parser.add_argument("--seeds", type=str, default=None)
    args = parser.parse_args()

    model_quantity = args.model_name
    ds_name = args.dataset_name
    train_ratio = args.train_ratio
    train_batch_size = args.train_batch_size
    train_epochs = args.train_epochs
    train_step_log = args.train_step_log
    train_lr = args.lr
    train_weight_decay = args.weight_decay
    train_dropout = args.dropout
    train_tau = args.tau

    hidden_dim = 128
    MULTI_SEEDS = [13]

    # ===== Paths =====
    dataset_dir = "./gnn_dataset"
    raw_dir = f"./dshg_graph_data/{model_quantity}"
    svd_dir = "./gnn_svd"
    train_dir = f"./dshg_result/{model_quantity}"
    data_device = "cpu"
    model_device = "cuda:0"
    train_device = "cuda:0"

    mkdir(f"./{dataset_dir}/{model_quantity}/")
    known_save_path = f"./{dataset_dir}/{model_quantity}/[known]{ds_name}.jsonl"
    unknown_save_path = f"./{dataset_dir}/{model_quantity}/[unknown]{ds_name}.jsonl"
    data_type_list = ["known", "unknown"]

    mkdir(raw_dir)
    mkdir(svd_dir)
    mkdir(train_dir)

    # ===== Load LLM =====
    print(f"Loading model: {model_quantity}...")
    print(f"Datasets:{ds_name}")
    model, tokenizer = load_model(
        MODEL_PATH[model_quantity],
        device_map=model_device,
        attn_implementation="eager",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    device = next(model.parameters()).device
    num_layers = model.model.config.num_hidden_layers
    print(f"Total transformer layers: {num_layers}")

    # Parse layer indices
    layer_indices = parse_layer_args(args.layers, num_layers)
    print(f"Layers to sweep: {layer_indices}")

    with torch.no_grad():
        # ===== SVD (same as run_dshg.py, layer-independent) =====
        print("Loading projection matrix...")
        svd_path = f"./{svd_dir}/[{model_quantity}]unembedding_svd.pt"
        if not os.path.exists(svd_path):
            w = model.lm_head.weight.data
            svd_res = torch.svd(w)
            V = svd_res.V.to(device)
            torch.save(svd_res, svd_path)
        else:
            _, _, V = torch.load(svd_path, map_location=device, weights_only=False)

        d = V.shape[1]
        reasoning_dim = max(args.proj_dim, d // 20)
        k = d - reasoning_dim
        V_S = V[:, :k]
        V_R = V[:, k:]

        print("=" * 20)

        # ===== Answer generation & annotation (same as run_dshg.py) =====
        if os.path.exists(known_save_path) and os.path.exists(unknown_save_path):
            print("known and unknown file exists, skip...")
            known_list = jsonlload(known_save_path)
            unknown_list = jsonlload(unknown_save_path)
        else:
            print(f"Loading dataset: {DATASET_PATH[ds_name]}...")
            ds = CustomDataset(
                name=ds_name,
                path=DATASET_PATH[ds_name],
                prompt_template=PROMPT_TEMPLATE[ds_name],
            )

            print("Loading DatasetJudge...")
            judge = DatasetJudge(
                bleurt_model_path=MODEL_PATH["BLEURT-20"],
                sen_sim_threshold=0.5,
                rouge_threshold=0.7,
            )

            with open(known_save_path, "w", encoding="utf-8") as f:
                f.write("")
            with open(unknown_save_path, "w", encoding="utf-8") as f:
                f.write("")

            print("Start get_isKnown...")
            known_list, unknown_list = get_isKnown(
                judge=judge,
                ds=ds,
                model=model,
                tokenizer=tokenizer,
                known_save_path=known_save_path,
                unknown_save_path=unknown_save_path,
                check_num=len(ds) // 20,
                max_new_tokens=64,
                temperature=0.5,
                top_k=5,
                top_p=0.99,
                num_beams=10,
                num_return_sequences=10,
            )
            known_list = [asdict(item) for item in known_list]
            unknown_list = [asdict(item) for item in unknown_list]
        print("=" * 20)

        # ===== Per-layer extraction (one at a time for memory safety) =====
        qa_list = {"known": known_list, "unknown": unknown_list}
        have_context = "{context}" in PROMPT_TEMPLATE[ds_name]

        for data_type in data_type_list:
            print(f"\nProcessing [{data_type}] data, checking per-layer caches...")
            for layer_idx in layer_indices:
                cache_path, is_cached = find_layer_cache(
                    raw_dir, data_type, ds_name, layer_idx, num_layers
                )
                if is_cached:
                    print(f"  Layer {layer_idx}: cached, skip extraction")
                    continue

                # Build QA inputs (same as run_dshg.py)
                all_qa = []
                all_hallucination_flag = []
                all_prompt_len = []
                all_question_ids = []

                for q_idx, item in enumerate(qa_list[data_type]):
                    prompt = item["prompt"]
                    prompt_token = []
                    if have_context:
                        prompt_token = (
                            tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
                        )
                        prompt = ""
                    for beam in item["result"]:
                        answer_token = (
                            tokenizer(prompt + beam["gen_text"], return_tensors="pt")
                            .input_ids[0]
                            .tolist()
                        )
                        all_qa.append(InputQA(prompt_token, answer_token))
                        all_hallucination_flag.append(not beam["score"]["is_correct"])
                        all_prompt_len.append(len(prompt_token))
                        all_question_ids.append(q_idx)

                # Extract THIS layer only (memory safe)
                key = f"model.layers.{layer_idx}"
                print(f"  Layer {layer_idx}: extracting...")
                all_emb, all_attn = get_hidden_state(
                    model=model,
                    tokenizer=tokenizer,
                    all_qa=all_qa,
                    key_list=[key],
                    save_device=data_device,
                    need_prompt=True,
                    output_attentions=True,
                )

                layer_data = {
                    "hidden_states": all_emb[key],
                    "attn_weights": all_attn[key],
                    "prompt_lens": all_prompt_len,
                    "labels": all_hallucination_flag,
                    "question_ids": all_question_ids,
                }
                torch.save(layer_data, cache_path)
                print(f"  Layer {layer_idx}: saved to {cache_path}")

                del all_emb, all_attn, layer_data
                torch.cuda.empty_cache()

        print("=" * 20)

    # ===== Release LLM =====
    print("Releasing LLM from GPU...")
    del model, tokenizer
    torch.cuda.empty_cache()

    device = torch.device(train_device)
    V_S = V_S.to(data_device)
    V_R = V_R.to(data_device)

    # Multi-seed setup
    if args.seeds is not None:
        multi_seeds = [int(s.strip()) for s in args.seeds.split(",")]
    else:
        multi_seeds = MULTI_SEEDS[:args.num_seeds]
    print(f"Multi-seed: {multi_seeds}")

    random_seed = 42

    # ===== Per-layer training =====
    layer_results = {}
    summary_dir = f"{train_dir}/[{ds_name}][layers][{args.proj_dim}_{hidden_dim}]"
    mkdir(summary_dir)

    for layer_idx in layer_indices:
        print(f"\n{'='*20} Layer {layer_idx} / {layer_indices[-1]} {'='*20}")

        # Per-layer output dir
        save_path_prefix = (
            f"{train_dir}/[{ds_name}][train_{int(train_ratio * 100):03d}]"
            f"[{args.proj_dim}_{hidden_dim}]_layer{layer_idx}"
        )

        # Skip training if results already exist (resume mode)
        result_json_path = f"{save_path_prefix}/train_result.json"
        if os.path.exists(result_json_path):
            print(f"  Found existing train_result.json, skip training")
            with open(result_json_path, encoding="utf-8") as f:
                layer_results[layer_idx] = json.load(f)
            r = layer_results[layer_idx]
            print(f"  Test={r['test_auroc']:.2%} ± {r['test_auroc_std']:.2%} "
                  f"(best seed={r['best_seed']})")
            continue

        mkdir(save_path_prefix)

        # Load cached raw data for this layer
        all_raw_data = {}
        for data_type in data_type_list:
            cache_path, _ = find_layer_cache(
                raw_dir, data_type, ds_name, layer_idx, num_layers
            )
            all_raw_data[data_type] = torch.load(
                cache_path, map_location=data_device, weights_only=False
            )

        # Split (deterministic — labels identical across layers)
        splits = split_raw_data(all_raw_data, train_ratio, random_seed)
        print(f"  train={len(splits['train'])}, val={len(splits['val'])}, "
              f"test={len(splits['test_known']) + len(splits['test_unknown'])}")

        # Build hypergraphs
        builder_kwargs = {
            "proj_dim": args.proj_dim,
            "V_S": V_S,
            "V_R": V_R,
            "tau": train_tau,
        }
        train_data, val_data, test_data = prepare_splits(
            all_raw_data, splits, build_dual_hypergraph, builder_kwargs,
        )

        # Multi-seed training
        seed_results = []
        best_model = None
        best_test_auroc = -1.0
        best_seed = -1

        for si, seed in enumerate(multi_seeds):
            print(f"\n  Layer {layer_idx} | Seed {si+1}/{len(multi_seeds)}: {seed}")

            seed_img_folder = f"{save_path_prefix}/auroc_img_seed{seed}"
            mkdir(seed_img_folder)

            res = train_hg(
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                proj_dim=args.proj_dim,
                hidden_dim=hidden_dim,
                num_layers=3,
                dropout=train_dropout,
                batch_size=train_batch_size,
                epochs=train_epochs,
                step_log=train_step_log,
                max_grad_norm=2.0,
                random_seed=seed,
                lr=train_lr,
                weight_decay=train_weight_decay,
                device=device,
                auroc_img_save_folder=seed_img_folder,
                patience=5,
            )

            seed_results.append({
                "seed": seed,
                "train_auroc": res.train_auroc,
                "val_auroc": res.val_auroc,
                "test_auroc": res.test_auroc,
            })
            print(f"    seed={seed}: Test={res.test_auroc:.2%} Val={res.val_auroc:.2%}")

            if res.test_auroc > best_test_auroc:
                best_test_auroc = res.test_auroc
                best_seed = seed
                if best_model is not None:
                    del best_model
                best_model = res.model
            else:
                del res

            torch.cuda.empty_cache()

        # Save best model for this layer
        torch.save(best_model, f"{save_path_prefix}/model.pt")

        # Aggregate
        test_aurocs = [r["test_auroc"] for r in seed_results]
        val_aurocs = [r["val_auroc"] for r in seed_results]
        train_aurocs = [r["train_auroc"] for r in seed_results]

        layer_results[layer_idx] = {
            "layer": layer_idx,
            "train_auroc": float(np.mean(train_aurocs)),
            "val_auroc": float(np.mean(val_aurocs)),
            "test_auroc": float(np.mean(test_aurocs)),
            "test_auroc_std": float(np.std(test_aurocs)),
            "best_seed": best_seed,
            "best_test_auroc": float(best_test_auroc),
            "seed_details": seed_results,
        }

        # Save per-layer result JSON
        with open(f"{save_path_prefix}/train_result.json", "w") as f:
            json.dump(layer_results[layer_idx], f, indent=2, ensure_ascii=False)

        del best_model, train_data, val_data, test_data, all_raw_data
        torch.cuda.empty_cache()

    # ===== Summary + plot =====
    print("\n" + "=" * 20)
    print("Layer Sweep Summary")
    print(f"{'Layer':>6} {'Train':>8} {'Val':>8} {'Test':>8} ± Std")
    print("-" * 40)
    for l in sorted(layer_results.keys()):
        r = layer_results[l]
        print(f"{l:>6} {r['train_auroc']:>8.2%} {r['val_auroc']:>8.2%} "
              f"{r['test_auroc']:>8.2%} ± {r['test_auroc_std']:>.2%}")
    print("=" * 20)

    # Save summary JSON
    summary_path = os.path.join(summary_dir, "layer_auroc.json")
    with open(summary_path, "w") as f:
        json.dump({
            "model_name": model_quantity,
            "dataset_name": ds_name,
            "proj_dim": args.proj_dim,
            "layers": layer_indices,
            "results": layer_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {summary_path}")

    # Plot
    plot_layer_auroc(layer_results, summary_dir, model_quantity, ds_name, args.proj_dim)

    print("\ndone.")
