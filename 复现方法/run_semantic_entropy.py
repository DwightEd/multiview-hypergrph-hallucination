"""run_semantic_entropy.py - Reproduce Semantic Entropy hallucination detection.

Faithfully follows semantic_uncertainty/uncertainty/uncertainty_measures/semantic_entropy.py:
  1. For each question, collect N beam generations (text)
  2. Cluster by semantic equivalence using NLI (DeBERTa-MNLI)
  3. Semantic Entropy = Shannon entropy over cluster frequencies: H = -Σ p_i log(p_i)
  4. AUROC(labels, entropy) where known→0, unknown→1

Label convention (matching Semantic Entropy paper):
  High entropy = diverse answers = uncertain = likely hallucination (label 1)
  Low  entropy = consistent answers = confident = likely correct (label 0)

Uses generation texts from HARP-Code's jsonl caches (no target LLM loading).
Requires NLI model: microsoft/deberta-v2-xlarge-mnli (configurable).

Usage:
    python run_semantic_entropy.py \
        --model_name Llama-3.1-8B \
        --datasets nq_open,truthful_qa,tydiqa,trivia_qa \
        --nli_model microsoft/deberta-v2-xlarge-mnli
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
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils import jsonlload
from project_config import ExperimentPaths, resolve_nli_source


# ============================================================
# NLI Entailment Model (faithful to EntailmentDeberta)
# ============================================================

class EntailmentDeberta:
    """NLI model for checking semantic implication between two texts.

    Faithful to semantic_entropy.py lines 26-46.
    Returns: 0=contradiction, 1=neutral, 2=entailment.
    """

    def __init__(self, model_name, device="cuda"):
        print(f"  Loading NLI model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()
        self.device = device
        self._cache = {}

    @torch.no_grad()
    def check_implication(self, text1, text2):
        """Check if text1 entails text2. Returns 0/1/2."""
        cache_key = (text1, text2)
        if cache_key in self._cache:
            return self._cache[cache_key]

        inputs = self.tokenizer(text1, text2, return_tensors="pt",
                                truncation=True, max_length=512).to(self.device)
        outputs = self.model(**inputs)
        logits = outputs.logits
        prediction = torch.argmax(F.softmax(logits, dim=1), dim=1).cpu().item()

        self._cache[cache_key] = prediction
        return prediction


# ============================================================
# Semantic Clustering (faithful to get_semantic_ids)
# ============================================================

def are_equivalent(text1, text2, nli_model, strict=False):
    """Check if two texts are semantically equivalent via bidirectional NLI.

    Faithful to semantic_entropy.py lines 172-186.
    Relaxed (default): no contradiction in either direction, not both neutral.
    Strict: both directions must be entailment.
    """
    impl_1 = nli_model.check_implication(text1, text2)
    impl_2 = nli_model.check_implication(text2, text1)

    assert impl_1 in [0, 1, 2] and impl_2 in [0, 1, 2]

    if strict:
        return (impl_1 == 2) and (impl_2 == 2)
    else:
        implications = [impl_1, impl_2]
        return (0 not in implications) and ([1, 1] != implications)


def get_semantic_ids(strings_list, nli_model, strict=False):
    """Group texts into semantic clusters via greedy transitive closure.

    Faithful to semantic_entropy.py lines 169-205.
    Returns list of cluster ids, e.g. [0, 1, 2, 1].
    """
    semantic_set_ids = [-1] * len(strings_list)
    next_id = 0

    for i, string1 in enumerate(strings_list):
        if semantic_set_ids[i] == -1:
            semantic_set_ids[i] = next_id
            for j in range(i + 1, len(strings_list)):
                if are_equivalent(string1, strings_list[j], nli_model, strict):
                    semantic_set_ids[j] = next_id
            next_id += 1

    assert -1 not in semantic_set_ids
    return semantic_set_ids


def cluster_assignment_entropy(semantic_ids):
    """Shannon entropy over cluster frequencies.

    Faithful to semantic_entropy.py lines 249-270.
    H = -Σ p_i * log(p_i) where p_i = count_i / N.
    """
    n_generations = len(semantic_ids)
    counts = np.bincount(semantic_ids)
    probabilities = counts / n_generations
    assert np.isclose(probabilities.sum(), 1), f"Probabilities sum to {probabilities.sum()}"
    entropy = -(probabilities * np.log(probabilities)).sum()
    return float(entropy)


# ============================================================
# Data loading
# ============================================================

def load_generations(model_name, dataset_name, data_dir):
    """Load known/unknown jsonl files. Returns (known_items, unknown_items).

    Each item has 'result' = list of beams with 'gen_text'.
    """
    model_data_dir = Path(data_dir) / model_name
    known_path = model_data_dir / f"[known]{dataset_name}.jsonl"
    unknown_path = model_data_dir / f"[unknown]{dataset_name}.jsonl"

    if not os.path.exists(known_path) or not os.path.exists(unknown_path):
        raise FileNotFoundError(
            f"Generation jsonl not found:\n  {known_path}\n  {unknown_path}\n"
            f"Run run_MVHTR.py first to generate and annotate answers."
        )

    known_items = jsonlload(known_path)
    unknown_items = jsonlload(unknown_path)
    return known_items, unknown_items


def extract_beam_texts(item):
    """Extract list of generation texts from one question item."""
    texts = []
    for beam in item.get("result", []):
        text = beam.get("gen_text", "").strip()
        if text:
            texts.append(text)
    return texts


# ============================================================
# Per-dataset evaluation
# ============================================================

def run_dataset(
    model_name, dataset_name, nli_model, data_dir,
    strict_entailment=False,
):
    """Run Semantic Entropy on one dataset. Returns (entropies, labels)."""
    print(f"\n{'='*20} {dataset_name} {'='*20}")
    known_items, unknown_items = load_generations(
        model_name, dataset_name, data_dir
    )
    print(f"  Known questions: {len(known_items)}")
    print(f"  Unknown questions: {len(unknown_items)}")

    all_entropies = []
    all_labels = []

    for label_val, items, tag in [(0, known_items, "known"), (1, unknown_items, "unknown")]:
        for idx, item in enumerate(tqdm(items, desc=f"  [{tag}]", leave=False)):
            texts = extract_beam_texts(item)
            if len(texts) < 2:
                # Need at least 2 generations to compute meaningful entropy
                all_entropies.append(0.0)
                all_labels.append(label_val)
                continue

            try:
                semantic_ids = get_semantic_ids(texts, nli_model, strict=strict_entailment)
                entropy = cluster_assignment_entropy(semantic_ids)
            except Exception as e:
                print(f"  [{tag} Q{idx}] Clustering error: {e}")
                entropy = 0.0

            all_entropies.append(entropy)
            all_labels.append(label_val)

    if len(set(all_labels)) < 2:
        print("  Only one class present, AUROC undefined.")
        return None, all_entropies, all_labels

    auroc = roc_auc_score(all_labels, all_entropies)
    print(f"  Semantic Entropy AUROC = {auroc:.4f}")
    return auroc, all_entropies, all_labels


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Semantic Entropy reproduction")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated")
    parser.add_argument("--nli_model", type=str, default=None,
                        help="Local path or Hugging Face ID for the NLI model")
    parser.add_argument("--strict_entailment", action="store_true",
                        help="Use strict bidirectional entailment (default: relaxed)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--work_dir", type=str, default=None)
    args = parser.parse_args()

    paths = ExperimentPaths.from_work_dir(args.work_dir)
    nli_source = resolve_nli_source(args.nli_model)
    datasets = [d.strip() for d in args.datasets.split(",")]
    device = args.device if torch.cuda.is_available() else "cpu"
    save_dir = Path(args.save_dir) if args.save_dir else (
        paths.result_dir / args.model_name / "semantic_entropy"
    )
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 50)
    print("Semantic Entropy Hallucination Detection")
    print("=" * 50)
    print(f"  Model:       {args.model_name}")
    print(f"  Datasets:    {datasets}")
    print(f"  NLI model:   {nli_source}")
    print(f"  Strict:      {args.strict_entailment}")
    print(f"  Device:      {device}")

    # Load NLI model once (shared across datasets)
    nli_model = EntailmentDeberta(nli_source, device=device)

    all_results = {}

    for ds in datasets:
        try:
            auroc, entropies, labels = run_dataset(
                args.model_name, ds, nli_model, paths.data_dir,
                strict_entailment=args.strict_entailment,
            )
            n_correct = sum(1 for l in labels if l == 0)
            n_halluc = sum(1 for l in labels if l == 1)

            all_results[ds] = {
                "auroc": auroc,
                "n_questions": len(labels),
                "n_known": n_correct,
                "n_unknown": n_halluc,
                "mean_entropy_known": float(np.mean([e for e, l in zip(entropies, labels) if l == 0])) if n_correct > 0 else None,
                "mean_entropy_unknown": float(np.mean([e for e, l in zip(entropies, labels) if l == 1])) if n_halluc > 0 else None,
            }

            # Save per-dataset details
            detail_path = os.path.join(save_dir, f"se_{ds}_details.json")
            with open(detail_path, "w", encoding="utf-8") as f:
                json.dump([
                    {"entropy": float(e), "label": int(l)}
                    for e, l in zip(entropies, labels)
                ], f, indent=2)

        except FileNotFoundError as e:
            print(f"\n[{ds}] {e}")
            all_results[ds] = None
        except Exception as e:
            print(f"\n[{ds}] ERROR: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            all_results[ds] = None

    # Summary
    print("\n" + "=" * 50)
    print("Semantic Entropy AUROC Summary")
    print(f"{'Dataset':<15} {'AUROC':>10} {'Known':>8} {'Unknown':>10} "
          f"{'H(known)':>10} {'H(unknown)':>10}")
    print("-" * 63)
    for ds, r in all_results.items():
        if r is None:
            print(f"{ds:<15} {'N/A':>10}")
            continue
        auroc_str = f"{r['auroc']:.4f}" if r["auroc"] is not None else "N/A"
        h_known = f"{r['mean_entropy_known']:.3f}" if r["mean_entropy_known"] else "—"
        h_unknown = f"{r['mean_entropy_unknown']:.3f}" if r["mean_entropy_unknown"] else "—"
        print(f"{ds:<15} {auroc_str:>10} {r['n_known']:>8} {r['n_unknown']:>10} "
              f"{h_known:>10} {h_unknown:>10}")
    print("=" * 50)

    # Save summary
    summary_path = os.path.join(save_dir, f"se_summary_{args.model_name}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": args.model_name,
            "nli_model": args.nli_model,
            "strict_entailment": args.strict_entailment,
            "datasets": datasets,
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {summary_path}")

    print("\ndone.")


if __name__ == "__main__":
    main()
