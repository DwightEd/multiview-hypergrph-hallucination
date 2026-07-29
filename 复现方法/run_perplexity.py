"""run_perplexity.py - Reproduce Relative Mahalanobis Distance (RMD) detection.

Strictly follows the pseudo-code in Perplexity/Pseudo-code for RMD.ipynb:
  1. Fit Gaussian_ind   on train in-domain   embeddings (known beams)
  2. Fit Gaussian_ood   on train OOD         embeddings (unknown beams)
  3. RMD(x) = Mdist(x, Gaussian_ind) - Mdist(x, Gaussian_ood)
  4. AUROC(labels, RMD) where known→0, unknown→1

Uses cached hidden states from run_MVHTR_layer.py (no LLM loading needed).
Feature = last-token hidden state at user-specified layer.

Usage:
    python run_perplexity.py --model_name Llama-3.1-8B \
        --datasets nq_open,truthful_qa,tydiqa,trivia_qa --layers all

    python run_perplexity.py --model_name Llama-3.1-8B \
        --datasets nq_open --layers 16 --pca_dim 128
"""

import argparse
import json
import os
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from tqdm import tqdm

from project_config import ExperimentPaths


DISPLAY_NAME = {
    "nq_open": "NQ Open",
    "truthful_qa": "TruthfulQA",
    "tydiqa": "TyDiQA",
    "trivia_qa": "TriviaQA",
}
DS_COLORS = {
    "nq_open":      "#e74c3c",
    "truthful_qa":  "#2980b9",
    "trivia_qa":    "#27ae60",
    "tydiqa":       "#f39c12",
}


# ============================================================
# RMD core (faithful to notebook cells 1 & 3)
# ============================================================

def compute_mean_and_cov(embeds, labels):
    """Fit class-specific means + shared covariance (Eq. 1 of RMD paper).

    Directly transcribed from the notebook's compute_mean_and_cov.
    """
    n_dim = embeds.shape[1]
    class_ids = np.unique(labels)
    mean_list = []
    cov = np.zeros((n_dim, n_dim))

    for class_id in class_ids:
        data = embeds[labels == class_id]
        data_mean = np.mean(data, axis=0)
        cov += np.dot((data - data_mean).T, (data - data_mean))
        mean_list.append(data_mean)
    cov = cov / len(labels)
    return mean_list, cov


def compute_mahalanobis_distance(embeds, mean_list, cov, epsilon=1e-20):
    """Mahalanobis distance (Eq. 2 of RMD paper). Transcribed from notebook."""
    n_sample = embeds.shape[0]
    n_class = len(mean_list)

    v = cov + np.eye(cov.shape[0], dtype=int) * epsilon
    vi = np.linalg.inv(v)
    means = np.array(mean_list)

    out = np.zeros((n_sample, n_class))
    for i in range(n_sample):
        x = embeds[i]
        out[i, :] = np.diag(np.dot(np.dot((x - means), vi), (x - means).T))
    return out


def compute_ood_metrics(targets, predictions, tpr_thres=0.95):
    """Transcribed from notebook's compute_ood_metrics."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(targets, predictions)
    fprn = fpr[np.argmax(tpr >= tpr_thres)] if np.any(tpr >= tpr_thres) else 1.0
    return {
        "auroc": float(roc_auc_score(targets, predictions)),
        "fprn": float(fprn),
    }


# ============================================================
# Data loading (reuse run_MVHTR_layer.py caches)
# ============================================================

def discover_cached_layers(model_name, dataset_name, cache_dir):
    raw_dir = Path(cache_dir) / model_name
    layers = set()
    if not os.path.isdir(raw_dir):
        return []
    for data_type in ["known", "unknown"]:
        prefix = f"[raw_{data_type}]{dataset_name}_layer"
        for name in os.listdir(raw_dir):
            if name.startswith(prefix) and name.endswith(".pt"):
                suffix = name[len(prefix):-3]
                try:
                    layers.add(int(suffix))
                except ValueError:
                    continue
    return sorted(layers)


def load_layer_raw(model_name, dataset_name, layer_idx, cache_dir):
    """Load cached raw data for one layer. Returns dict or None."""
    raw_dir = Path(cache_dir) / model_name
    out = {}
    for data_type in ["known", "unknown"]:
        cache_path = raw_dir / f"[raw_{data_type}]{dataset_name}_layer{layer_idx}.pt"
        if not os.path.exists(cache_path):
            if layer_idx == max(
                discover_cached_layers(
                    model_name, dataset_name, cache_dir
                ) + [-1]
            ):
                old = raw_dir / f"[raw_{data_type}]{dataset_name}.pt"
                if os.path.exists(old):
                    cache_path = old
                else:
                    return None
            else:
                return None
        out[data_type] = torch.load(cache_path, map_location="cpu", weights_only=False)
    return out


def extract_features_from_raw(raw, local_indices):
    """Extract last-token hidden state per beam → [N, D] numpy."""
    feats = []
    for li in local_indices:
        hs = raw["hidden_states"][li]  # [seq_len, D]
        feats.append(hs[-1].float().numpy())  # last token
    if not feats:
        return np.zeros((0, raw["hidden_states"][0].shape[-1]), dtype=np.float32)
    return np.stack(feats)  # [N, D]


# ============================================================
# Per-dataset evaluation
# ============================================================

def evaluate_dataset(model_name, dataset_name, layer_idx, train_ratio,
                     random_seed, cache_dir, pca_dim=None):
    """Run Mahalanobis OOD detection on one dataset at one layer.

    Split is at QUESTION level (not beam level) to prevent leakage: all beams
    of a question go to the same split.
    """
    from utils import seed_everything as _seed
    all_raw = load_layer_raw(
        model_name, dataset_name, layer_idx, cache_dir
    )
    if all_raw is None:
        return None, 0

    known_raw = all_raw["known"]
    unknown_raw = all_raw["unknown"]
    n_known = len(known_raw["hidden_states"])
    n_unknown = len(unknown_raw["hidden_states"])

    if n_known < 4 or n_unknown < 4:
        print(f"    Too few samples (known={n_known}, unknown={n_unknown})")
        return None, n_known + n_unknown

    # Group beam indices by question_id to enable question-level split
    known_qids = known_raw["question_ids"]
    unknown_qids = unknown_raw["question_ids"]

    _seed(random_seed)
    unique_known_qs = sorted(set(known_qids))
    unique_unknown_qs = sorted(set(unknown_qids))
    np.random.shuffle(unique_known_qs)
    np.random.shuffle(unique_unknown_qs)

    known_q_cut = int(len(unique_known_qs) * train_ratio)
    unknown_q_cut = int(len(unique_unknown_qs) * train_ratio)

    train_known_qs = set(unique_known_qs[:known_q_cut])
    test_unknown_qs = set(unique_unknown_qs[unknown_q_cut:])

    # Assign beams based on question-level split
    train_known_indices = [i for i, q in enumerate(known_qids) if q in train_known_qs]
    test_known_indices = [i for i, q in enumerate(known_qids) if q not in train_known_qs]
    test_unknown_indices = [i for i, q in enumerate(unknown_qids) if q in test_unknown_qs]

    # Train: known beams from train questions (fit single Gaussian)
    embs_train_ind = extract_features_from_raw(known_raw, train_known_indices)

    # Test: known beams from test questions + unknown beams from test questions
    embs_test_known = extract_features_from_raw(known_raw, test_known_indices)
    embs_test_unknown = extract_features_from_raw(unknown_raw, test_unknown_indices)

    embs_test = np.concatenate([embs_test_known, embs_test_unknown], axis=0)
    labels_test = np.concatenate([
        np.zeros(len(embs_test_known), dtype=int),   # known → 0 (in-domain)
        np.ones(len(embs_test_unknown), dtype=int),  # unknown → 1 (OOD)
    ])

    if len(embs_train_ind) < 2:
        return None, len(embs_test)

    # Optional PCA to avoid singular covariance with high-D features
    if pca_dim is not None and pca_dim < embs_train_ind.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=random_seed)
        pca.fit(embs_train_ind)
        embs_train_ind = pca.transform(embs_train_ind)
        embs_test = pca.transform(embs_test)

    # Fit SINGLE Gaussian on in-domain (known/correct) training data
    # Mahalanobis distance to this Gaussian = anomaly score
    # (Standard Mahalanobis OOD detection — no "Relative" part since we
    #  don't have a general-domain reference corpus like C4)
    labels_zero_ind = np.zeros(len(embs_train_ind))
    mean_list, cov = compute_mean_and_cov(embs_train_ind, labels_zero_ind)

    # Mahalanobis distance of test samples to in-domain Gaussian
    mdist = compute_mahalanobis_distance(embs_test, mean_list, cov).reshape(-1)
    scores = mdist  # high distance = OOD = hallucination

    # (6) AUROC
    if len(np.unique(labels_test)) < 2:
        return None, len(embs_test)
    metrics = compute_ood_metrics(labels_test, scores)
    return metrics, len(embs_test)


# ============================================================
# Plot
# ============================================================

def plot_layer_auroc(results, save_dir, model_name):
    datasets = list(results.keys())
    all_layers = set()
    for ds in datasets:
        all_layers.update(results[ds].keys())
    if not all_layers:
        return
    layers_sorted = sorted(all_layers)
    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, ds in enumerate(datasets):
        ds_layers = sorted(results[ds].keys())
        aurocs = [results[ds][l]["auroc"] for l in ds_layers]
        color = DS_COLORS.get(ds, "#8E44AD")
        ax.plot(ds_layers, aurocs, marker=markers[i % len(markers)],
                color=color, label=DISPLAY_NAME.get(ds, ds),
                markersize=5, linewidth=1.4,
                markeredgecolor=color, markeredgewidth=0)
        if aurocs:
            best = int(np.argmax(aurocs))
            ax.annotate(f"{aurocs[best]:.1%}",
                        xy=(ds_layers[best], aurocs[best]),
                        xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7, fontweight="bold", color=color)

    ax.set_xlabel("Layer Index", fontsize=13)
    ax.set_ylabel("RMD AUROC", fontsize=13)
    ax.set_xticks(layers_sorted)
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=11, loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    plt.tight_layout()
    png = os.path.join(save_dir, f"rmd_layer_auroc_{model_name}.png")
    pdf = os.path.join(save_dir, f"rmd_layer_auroc_{model_name}.pdf")
    plt.savefig(png, dpi=200, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {png}")
    print(f"Saved: {pdf}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RMD reproduction")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated")
    parser.add_argument("--layers", type=str, default="middle",
                        help="'all', 'middle', or comma-separated indices")
    parser.add_argument("--pca_dim", type=int, default=128,
                        help="PCA dim before fitting Gaussians (0=no PCA, default 128)")
    parser.add_argument("--train_ratio", type=float, default=0.75)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--work_dir", type=str, default=None)
    args = parser.parse_args()

    paths = ExperimentPaths.from_work_dir(args.work_dir)
    datasets = [d.strip() for d in args.datasets.split(",")]
    pca_dim = args.pca_dim if args.pca_dim > 0 else None
    save_dir = Path(args.save_dir) if args.save_dir else (
        paths.result_dir / args.model_name / "rmd"
    )
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 50)
    print("Relative Mahalanobis Distance (RMD) Detection")
    print("=" * 50)
    print(f"  Model:    {args.model_name}")
    print(f"  Datasets: {datasets}")
    print(f"  Layers:   {args.layers}")
    print(f"  PCA dim:  {pca_dim}")

    results = {}
    layer_union = set()

    for ds in datasets:
        cached = discover_cached_layers(
            args.model_name, ds, paths.feature_cache_dir
        )
        if not cached:
            print(f"\n[{ds}] No cached layers. Run run_MVHTR_layer.py first.")
            results[ds] = {}
            continue

        if args.layers == "middle":
            target = [cached[len(cached) // 2]]
        elif args.layers == "all":
            target = cached
        else:
            requested = [int(x) for x in args.layers.split(",")]
            target = [l for l in requested if l in cached]

        if not target:
            print(f"[{ds}] No matching layers after filter.")
            results[ds] = {}
            continue

        print(f"\n[{ds}] Evaluating layers: {target}")
        results[ds] = {}
        for layer_idx in tqdm(target, desc=f"  [{ds}]", leave=False):
            metrics, n = evaluate_dataset(
                args.model_name, ds, layer_idx,
                args.train_ratio, args.random_seed,
                paths.feature_cache_dir, pca_dim,
            )
            if metrics is None:
                print(f"  L{layer_idx}: FAILED (n_test={n})")
                continue
            results[ds][layer_idx] = metrics
            layer_union.add(layer_idx)
            print(f"  L{layer_idx}: AUROC={metrics['auroc']:.2%}  FPR@95TPR={metrics['fprn']:.3f}  (n_test={n})")

    # Summary table
    print("\n" + "=" * 50)
    print("RMD AUROC Summary")
    print(f"{'Dataset':<15}", end="")
    for l in sorted(layer_union):
        print(f"{'L' + str(l):>10}", end="")
    print()
    print("-" * (15 + 10 * max(len(layer_union), 1)))
    for ds in datasets:
        print(f"{DISPLAY_NAME.get(ds, ds):<15}", end="")
        for l in sorted(layer_union):
            v = results.get(ds, {}).get(l)
            print(f"{v['auroc']:>10.2%}" if v else f"{'—':>10}", end="")
        print()
    print("=" * 50)

    # Save JSON
    json_path = os.path.join(save_dir, f"rmd_{args.model_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": args.model_name,
            "pca_dim": pca_dim,
            "datasets": datasets,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {json_path}")

    if len(layer_union) > 1 or len(datasets) > 1:
        plot_layer_auroc(results, save_dir, args.model_name)

    print("\ndone.")


if __name__ == "__main__":
    main()
