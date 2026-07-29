"""run_haloscope.py - Reproduce HaloScope hallucination detection.

Faithfully follows haloscope/hal_det_llama.py + linear_probe.py:
  1. Extract last-token hidden states for ALL cached layers
  2. Split: wild (train) / eval (val) / test
  3. SVD search on eval → best (k, layer) via AUROC
  4. PCA project wild at best layer → scores → threshold → pseudo-labels
  5. Train NonLinearClassifier MLP (feat→1024→1) on pseudo-labeled wild
  6. Select best threshold on eval, report test AUROC

Label convention (matching HaloScope):
  known (correct) → 1 (factual), unknown (hallucination) → 0

Uses cached layer data from run_MVHTR_layer.py (no LLM loading).

Usage:
    python run_haloscope.py --model_name Llama-3.1-8B \
        --datasets nq_open,truthful_qa,tydiqa,trivia_qa
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from project_config import ExperimentPaths


# ============================================================
# NonLinearClassifier (from haloscope/linear_probe.py)
# ============================================================

class NonLinearClassifier(nn.Module):
    """MLP probe: feat_dim → 1024 → 1 (from linear_probe.py lines 30-42)."""
    def __init__(self, feat_dim, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(feat_dim, 1024)
        self.fc3 = nn.Linear(1024, 1)

    def forward(self, features):
        x = F.relu(self.fc1(features))
        x = self.fc3(x)
        return x


# ============================================================
# SVD scoring (from hal_det_llama.py svd_embed_score)
# ============================================================

def svd_project_scores(embeddings, k, use_gpu=True):
    """SVD project embeddings onto top-k components, return L2 norm scores.

    Faithful to hal_det_llama.py lines 469-477:
        _, sin_value, V_p = torch.linalg.svd(centered)
        projection = V_p[:k, :].T
        scores = sqrt(sum((centered @ projection)^2, axis=1))
    """
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    if use_gpu and torch.cuda.is_available():
        t = torch.from_numpy(centered).cuda()
        _, _, V_p = torch.linalg.svd(t)
        projection = V_p[:k, :].T.cpu().numpy()
    else:
        _, _, V_p = np.linalg.svd(centered, full_matrices=False)
        projection = V_p[:k, :].T

    proj_scores = np.matmul(centered, projection)          # [N, k]
    scores = np.sqrt(np.sum(proj_scores ** 2, axis=1))     # [N]
    return scores


def svd_search_best(embed_layerwise, labels, k_range=(1, 11), use_gpu=True):
    """Search over (k, layer) to find best AUROC on the given data.

    Faithful to svd_embed_score: tries both sign directions.
    Returns dict with best k, layer, sign, scores.
    """
    best = {"auroc": -1}
    n_layers = embed_layerwise.shape[1]

    for k in tqdm(range(k_range[0], k_range[1]), desc="  SVD k", leave=False):
        for layer in range(n_layers):
            emb = embed_layerwise[:, layer, :]  # [N, D]
            scores = svd_project_scores(emb, k, use_gpu)

            # Try both signs (representation engineering convention)
            auroc_pos = roc_auc_score(labels, scores)
            auroc_neg = roc_auc_score(labels, -scores)

            if auroc_pos >= auroc_neg:
                auroc, sign = auroc_pos, 1
            else:
                auroc, sign = auroc_neg, -1

            if auroc > best["auroc"]:
                best = {
                    "auroc": auroc, "k": k, "layer": layer, "sign": sign,
                    "scores": sign * scores,
                }
    return best


# ============================================================
# MLP probe training (from linear_probe.py get_linear_acc + train)
# ============================================================

def train_mlp_probe(features, labels, epochs=50, lr=0.05, weight_decay=0.0003,
                    batch_size=512, cosine=True, device="cuda"):
    """Train NonLinearClassifier with SGD + cosine LR + BCE loss.

    Faithful to get_linear_acc (epochs=50, lr=0.05, wd=0.0003, cosine=True).
    """
    feat_dim = features.shape[1]
    classifier = NonLinearClassifier(feat_dim).to(device)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=lr,
                                 momentum=0.9, weight_decay=weight_decay)

    feat_tensor = torch.from_numpy(features).float().to(device)
    label_tensor = torch.from_numpy(labels).long().to(device)
    n = len(labels)
    best_state = None
    best_acc = 0

    for epoch in range(1, epochs + 1):
        # Cosine LR schedule
        eta_min = lr * (0.2 ** 3)
        cur_lr = eta_min + (lr - eta_min) * (1 + math.cos(math.pi * epoch / epochs)) / 2
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        classifier.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            output = classifier(feat_tensor[idx]).view(-1)
            loss = F.binary_cross_entropy_with_logits(output, label_tensor[idx].float())
            loss.backward()
            optimizer.step()

        # Evaluate (train accuracy for best-state selection)
        classifier.eval()
        with torch.no_grad():
            output = classifier(feat_tensor).view(-1)
            pred = (torch.sigmoid(output) > 0.5).long()
            acc = (pred == label_tensor).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(classifier.state_dict())

    if best_state is not None:
        classifier.load_state_dict(best_state)
    return classifier


def mlp_score(classifier, features, device="cuda"):
    """Get sigmoid probabilities from trained MLP."""
    classifier.eval()
    with torch.no_grad():
        feat = torch.from_numpy(features).float().to(device)
        return torch.sigmoid(classifier(feat).view(-1)).cpu().numpy()


# ============================================================
# Data loading
# ============================================================

def discover_cached_layers(model_name, dataset_name, cache_dir):
    raw_dir = Path(cache_dir) / model_name
    layers = set()
    if not os.path.isdir(raw_dir):
        return []
    for dt in ["known", "unknown"]:
        prefix = f"[raw_{dt}]{dataset_name}_layer"
        for name in os.listdir(raw_dir):
            if name.startswith(prefix) and name.endswith(".pt"):
                try:
                    layers.add(int(name[len(prefix):-3]))
                except ValueError:
                    continue
    return sorted(layers)


def load_all_layers(model_name, dataset_name, layer_indices, cache_dir):
    """Load cached data for all layers. Returns:
        embed_layerwise: [N_total, n_layers, hidden_dim]
        labels: [N_total]  (1=known/correct, 0=unknown/hallucination)
    """
    # Load first layer to get total sample count + labels
    raw_dir = Path(cache_dir) / model_name
    all_raw = {}
    for dt in ["known", "unknown"]:
        cache = raw_dir / f"[raw_{dt}]{dataset_name}_layer{layer_indices[0]}.pt"
        if not os.path.exists(cache):
            cache_old = raw_dir / f"[raw_{dt}]{dataset_name}.pt"
            cache = cache_old if os.path.exists(cache_old) else cache
        all_raw[dt] = torch.load(cache, map_location="cpu", weights_only=False)

    known_hs = all_raw["known"]["hidden_states"]
    unknown_hs = all_raw["unknown"]["hidden_states"]
    n_known = len(known_hs)
    n_unknown = len(unknown_hs)
    n_total = n_known + n_unknown
    hidden_dim = known_hs[0].shape[-1]

    labels = np.concatenate([np.ones(n_known), np.zeros(n_unknown)]).astype(int)

    # Build layer-wise features
    embed_layerwise = np.zeros((n_total, len(layer_indices), hidden_dim), dtype=np.float32)

    for li, layer_idx in enumerate(tqdm(layer_indices, desc=f"  Loading [{dataset_name}]", leave=False)):
        if li > 0:
            for dt in ["known", "unknown"]:
                cache = raw_dir / f"[raw_{dt}]{dataset_name}_layer{layer_idx}.pt"
                if not os.path.exists(cache):
                    cache_old = raw_dir / f"[raw_{dt}]{dataset_name}.pt"
                    cache = cache_old if os.path.exists(cache_old) else cache
                all_raw[dt] = torch.load(cache, map_location="cpu", weights_only=False)
            known_hs = all_raw["known"]["hidden_states"]
            unknown_hs = all_raw["unknown"]["hidden_states"]

        for i in range(n_known):
            embed_layerwise[i, li, :] = known_hs[i][-1].float().numpy()
        for i in range(n_unknown):
            embed_layerwise[n_known + i, li, :] = unknown_hs[i][-1].float().numpy()

    return embed_layerwise, labels


# ============================================================
# Stratified split (wild / eval / test)
# ============================================================

def stratified_split(labels, wild_ratio=0.6, val_ratio=0.2, seed=41):
    """Split indices stratified by label. Returns (wild_idx, val_idx, test_idx)."""
    rng = np.random.RandomState(seed)
    wild_idx, val_idx, test_idx = [], [], []

    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_wild = int(n * wild_ratio)
        n_val = int(n * val_ratio)
        wild_idx.extend(idx[:n_wild])
        val_idx.extend(idx[n_wild:n_wild + n_val])
        test_idx.extend(idx[n_wild + n_val:])

    rng.shuffle(wild_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return np.array(wild_idx), np.array(val_idx), np.array(test_idx)


# ============================================================
# Full HaloScope pipeline per dataset
# ============================================================

def run_haloscope_dataset(model_name, dataset_name, layer_indices, device,
                          cache_dir, seed=41, k_range=(1, 11),
                          n_thresholds=39):
    """Run full HaloScope pipeline on one dataset.

    Returns dict with auroc_svd (direct projection) and auroc_mlp (probe).
    """
    print(f"\n{'='*20} {dataset_name} {'='*20}")

    # 1. Load all layers
    embed_layerwise, labels = load_all_layers(
        model_name, dataset_name, layer_indices, cache_dir
    )
    print(f"  Samples: {len(labels)} (known={int(labels.sum())}, unknown={len(labels) - int(labels.sum())})")
    print(f"  Layers: {len(layer_indices)}, hidden_dim: {embed_layerwise.shape[2]}")

    # 2. Split
    wild_idx, val_idx, test_idx = stratified_split(labels, 0.6, 0.2, seed=seed)
    print(f"  Split: wild={len(wild_idx)}, eval={len(val_idx)}, test={len(test_idx)}")

    # 3. SVD search on eval set → best (k, layer, sign)
    embed_eval = embed_layerwise[val_idx]
    labels_eval = labels[val_idx]
    svd_best = svd_search_best(embed_eval, labels_eval, k_range=k_range)
    print(f"  SVD best: k={svd_best['k']}, layer_idx={svd_best['layer']}, "
          f"AUROC={svd_best['auroc']:.4f}")

    best_layer = svd_best["layer"]
    best_k = svd_best["k"]
    best_sign = svd_best["sign"]

    # 4. PCA on wild at best layer → wild scores
    embed_wild_bl = embed_layerwise[wild_idx, best_layer, :]
    embed_test_bl = embed_layerwise[test_idx, best_layer, :]
    labels_test = labels[test_idx]

    pca = PCA(n_components=best_k).fit(embed_wild_bl)
    projection = pca.components_.T  # [D, k]
    wild_proj = np.matmul(embed_wild_bl - pca.mean_, projection)
    wild_scores = np.sqrt(np.sum(wild_proj ** 2, axis=1)) * best_sign

    # Direct projection on test set (SVD-only baseline)
    test_proj = np.matmul(embed_test_bl - pca.mean_, projection)
    test_scores_svd = np.sqrt(np.sum(test_proj ** 2, axis=1)) * best_sign
    auroc_svd = roc_auc_score(labels_test, test_scores_svd)
    print(f"  Direct SVD projection test AUROC: {auroc_svd:.4f}")

    # 5. Threshold sweep + MLP training
    thresholds = np.linspace(0, 1, num=n_thresholds + 2)[1:-1]
    best_threshold = 0.5
    best_auroc_val = -1
    best_clf = None

    for thres in tqdm(thresholds, desc="  Threshold sweep", leave=False):
        thres_score = np.sort(wild_scores)[int(len(wild_scores) * thres)]
        true_mask = wild_scores > thres_score
        false_mask = ~true_mask

        if true_mask.sum() < 2 or false_mask.sum() < 2:
            continue

        # Pseudo-label: high score → 1, low score → 0
        embed_train = np.concatenate([
            embed_wild_bl[true_mask],
            embed_wild_bl[false_mask],
        ], axis=0)
        label_train = np.concatenate([
            np.ones(true_mask.sum()),
            np.zeros(false_mask.sum()),
        ])

        clf = train_mlp_probe(embed_train, label_train,
                              epochs=50, lr=0.05, weight_decay=0.0003,
                              batch_size=512, device=device)

        # Evaluate on eval set
        embed_eval_bl = embed_layerwise[val_idx, best_layer, :]
        eval_probs = mlp_score(clf, embed_eval_bl, device)
        auroc_val = roc_auc_score(labels_eval, eval_probs)

        if auroc_val > best_auroc_val:
            best_auroc_val = auroc_val
            best_threshold = thres
            best_clf = clf

        del clf
        torch.cuda.empty_cache()

    print(f"  Best threshold: {best_threshold:.3f} (eval AUROC={best_auroc_val:.4f})")

    # 6. Final test evaluation with best MLP
    test_probs = mlp_score(best_clf, embed_test_bl, device)
    auroc_mlp = roc_auc_score(labels_test, test_probs)
    print(f"  MLP probe test AUROC: {auroc_mlp:.4f}")

    del best_clf
    torch.cuda.empty_cache()

    return {
        "auroc_svd_direct": float(auroc_svd),
        "auroc_mlp_probe": float(auroc_mlp),
        "best_k": int(best_k),
        "best_layer_idx": int(best_layer),
        "best_layer": int(layer_indices[best_layer]) if best_layer < len(layer_indices) else -1,
        "best_threshold": float(best_threshold),
        "n_wild": int(len(wild_idx)),
        "n_eval": int(len(val_idx)),
        "n_test": int(len(test_idx)),
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="HaloScope reproduction")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated")
    parser.add_argument("--k_range_start", type=int, default=1)
    parser.add_argument("--k_range_end", type=int, default=11)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--work_dir", type=str, default=None)
    args = parser.parse_args()

    paths = ExperimentPaths.from_work_dir(args.work_dir)
    datasets = [d.strip() for d in args.datasets.split(",")]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir) if args.save_dir else (
        paths.result_dir / args.model_name / "haloscope"
    )
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 50)
    print("HaloScope Hallucination Detection")
    print("=" * 50)
    print(f"  Model:    {args.model_name}")
    print(f"  Datasets: {datasets}")
    print(f"  k range:  [{args.k_range_start}, {args.k_range_end})")
    print(f"  Device:   {device}")

    all_results = {}

    for ds in datasets:
        cached = discover_cached_layers(
            args.model_name, ds, paths.feature_cache_dir
        )
        if not cached:
            print(f"\n[{ds}] No cached layers. Run run_MVHTR_layer.py first.")
            all_results[ds] = None
            continue

        try:
            result = run_haloscope_dataset(
                args.model_name, ds, cached, device,
                paths.feature_cache_dir,
                seed=args.seed,
                k_range=(args.k_range_start, args.k_range_end),
            )
            all_results[ds] = result
        except Exception as e:
            print(f"\n[{ds}] ERROR: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            all_results[ds] = None

    # Summary
    print("\n" + "=" * 50)
    print("HaloScope AUROC Summary")
    print(f"{'Dataset':<15} {'SVD-direct':>12} {'MLP-probe':>12} {'k':>5} {'layer':>6}")
    print("-" * 50)
    for ds, r in all_results.items():
        if r is None:
            print(f"{ds:<15} {'N/A':>12} {'N/A':>12} {'—':>5} {'—':>6}")
        else:
            print(f"{ds:<15} {r['auroc_svd_direct']:>12.2%} {r['auroc_mlp_probe']:>12.2%} "
                  f"{r['best_k']:>5} {r['best_layer']:>6}")
    print("=" * 50)

    # Save JSON
    json_path = os.path.join(save_dir, f"haloscope_{args.model_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": args.model_name,
            "datasets": datasets,
            "seed": args.seed,
            "k_range": [args.k_range_start, args.k_range_end],
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {json_path}")

    print("\ndone.")


if __name__ == "__main__":
    main()
