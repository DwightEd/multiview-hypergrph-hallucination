"""run_lexical_similarity.py - Reproduce Lexical Similarity hallucination detection.

Faithful to Lin et al. 2022 "Towards Collaborative Neural-Symbolic Graph Semantic
Parsing via Uncertainty" + eigenscore/func/metric.py:

    LexiSim(Q) = (2 / (N*(N-1))) * Σ_{i<j} ROUGE-L(text_i, text_j)

where text_1..N are N generations from the model for the same prompt.

Lin et al. 2022 applies the Lin 2004 ROUGE-L metric in an uncertainty framework.
The reference EigenScore implementation (eigenscore/pipeline/generate.py) obtains
the N generations with temperature sampling:
    do_sample=True, temperature=0.5, top_p=0.95, num_return_sequences=10
NOT beam search.

Label convention (matches paper + Semantic Entropy):
  High LexiSim = consistent samples = confident = likely correct     → label 0
  Low  LexiSim = diverse samples   = uncertain  = likely hallucination → label 1
  AUROC = roc_auc(labels, -LexiSim)  so high score → label 1

Two modes:
  1. --use_sampling (RECOMMENDED — faithful to paper):
       Loads the target LLM and generates N samples per question via temperature
       sampling, then computes pairwise ROUGE-L. This is the real reproduction.
       Requires GPU.

  2. Cached mode (default, no LLM):
       Reads existing jsonl caches (produced by run_MVHTR.py via beam search with
       num_beams=10 and do_sample commented out). Beam search is near-deterministic
       so pairwise ROUGE-L has little discriminative power; AUROC ~0.55 is expected
       and is NOT a bug — it is the well-known limitation of diversity-based
       uncertainty metrics on beam-search data.

Usage:
    # Faithful reproduction (needs GPU + LLM)
    python run_lexical_similarity.py \\
        --model_name Llama-3.1-8B \\
        --datasets nq_open,truthful_qa,tydiqa,trivia_qa \\
        --use_sampling --temperature 0.5 --num_samples 10

    # Quick sanity check on cached beam-search data (no GPU)
    python run_lexical_similarity.py \\
        --model_name Llama-3.1-8B \\
        --datasets nq_open,truthful_qa,tydiqa,trivia_qa
"""

import argparse
import json
import os

import numpy as np
import torch
from rouge_score import rouge_scorer
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from utils import jsonlload, load_model


# ============================================================
# Lexical Similarity (faithful to eigenscore/func/metric.py)
# ============================================================

# Global ROUGE evaluator — same config as original
rouge_evaluator = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def get_rouge(rouge, generation, reference):
    """Compute ROUGE-L F-measure between two texts.

    Faithful to eigenscore/func/metric.py getRouge (lines 15-19).
    """
    results = rouge.score(target=reference, prediction=generation)
    return results["rougeL"].fmeasure


def get_lexical_sim(generated_texts):
    """Average pairwise ROUGE-L F1 among N generations.

    Faithful to eigenscore/func/metric.py getLexicalSim (lines 93-101):
        LexicalSim = sum of ROUGE-L over all pairs / C(N,2)
    """
    n = len(generated_texts)
    if n < 2:
        return 0.0

    total_sim = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            total_sim += get_rouge(rouge_evaluator, generated_texts[i], generated_texts[j])

    return total_sim / (n * (n - 1) / 2)


# ============================================================
# Data loading
# ============================================================

def load_generations(model_name, dataset_name):
    """Load known/unknown jsonl files."""
    dataset_dir = "./gnn_dataset"
    known_path = f"./{dataset_dir}/{model_name}/[known]{dataset_name}.jsonl"
    unknown_path = f"./{dataset_dir}/{model_name}/[unknown]{dataset_name}.jsonl"

    if not os.path.exists(known_path) or not os.path.exists(unknown_path):
        raise FileNotFoundError(
            f"Generation jsonl not found:\n  {known_path}\n  {unknown_path}\n"
            f"Run run_MVHTR.py first."
        )

    return jsonlload(known_path), jsonlload(unknown_path)


def extract_beam_texts(item):
    """Extract list of generation texts from one question item."""
    texts = []
    for beam in item.get("result", []):
        text = beam.get("gen_text", "").strip()
        if text:
            texts.append(text)
    return texts


def extract_prompt(item):
    """Extract the prompt text from one question item."""
    return item.get("prompt", "")


# ============================================================
# Temperature-sampling generation (faithful to paper)
# ============================================================

@torch.no_grad()
def generate_samples(model, tokenizer, prompt, n_samples, temperature, device,
                     top_p=0.95, top_k=50, max_new_tokens=64):
    """Generate N stochastic samples for one prompt.

    Matches eigenscore/pipeline/generate.py sampling config:
        do_sample=True, temperature, top_p, top_k, num_return_sequences.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs.input_ids.shape[1]

    outputs = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        num_return_sequences=n_samples,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )

    samples = []
    for seq in outputs:
        gen_ids = seq[input_len:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        # Cut at first newline (model often adds trailing context)
        text = text.split("\n")[0].strip()
        if text:
            samples.append(text)
    return samples


# ============================================================
# Per-dataset evaluation
# ============================================================

def run_dataset_cached(model_name, dataset_name):
    """Cached mode: use beam-search outputs in jsonl. Returns (auroc, scores, labels)."""
    print(f"\n{'='*20} {dataset_name} (cached beam search) {'='*20}")
    known_items, unknown_items = load_generations(model_name, dataset_name)
    print(f"  Known items: {len(known_items)}, Unknown items: {len(unknown_items)}")

    all_scores = []
    all_labels = []

    # Per question: use the beams already stored.
    # Label 0 = known question (model can answer), 1 = unknown (hallucinates).
    for label_val, items, tag in [(0, known_items, "known"), (1, unknown_items, "unknown")]:
        for item in tqdm(items, desc=f"  [{tag}]", leave=False):
            beams = extract_beam_texts(item)
            if len(beams) < 2:
                continue
            score = get_lexical_sim(beams)
            all_scores.append(score)
            all_labels.append(label_val)

    n_pos = sum(all_labels)
    n_neg = len(all_labels) - n_pos
    print(f"  Evaluated: {len(all_labels)} (label_1={n_pos}, label_0={n_neg})")

    if len(set(all_labels)) < 2:
        print("  Only one class present, AUROC undefined.")
        return None, all_scores, all_labels

    auroc = roc_auc_score(all_labels, [-s for s in all_scores])
    print(f"  Lexical Similarity AUROC = {auroc:.4f}  (beam search — expect ~0.55)")
    return auroc, all_scores, all_labels


def run_dataset_sampling(model, tokenizer, model_name, dataset_name, device,
                         n_samples, temperature, max_new_tokens=64):
    """Sampling mode: re-generate N samples per question with temperature sampling.
    This is the faithful reproduction of Lin et al. 2022 / EigenScore."""
    print(f"\n{'='*20} {dataset_name} (temperature sampling, T={temperature}, N={n_samples}) {'='*20}")
    known_items, unknown_items = load_generations(model_name, dataset_name)
    print(f"  Known questions: {len(known_items)}, Unknown questions: {len(unknown_items)}")

    all_scores = []
    all_labels = []

    for label_val, items, tag in [(0, known_items, "known"), (1, unknown_items, "unknown")]:
        for item in tqdm(items, desc=f"  [{tag}]", leave=False):
            prompt = extract_prompt(item)
            if not prompt:
                continue
            samples = generate_samples(
                model, tokenizer, prompt, n_samples, temperature, device,
                max_new_tokens=max_new_tokens,
            )
            if len(samples) < 2:
                continue
            score = get_lexical_sim(samples)
            all_scores.append(score)
            all_labels.append(label_val)

    n_pos = sum(all_labels)
    n_neg = len(all_labels) - n_pos
    print(f"  Evaluated: {len(all_labels)} (label_1={n_pos}, label_0={n_neg})")

    if len(set(all_labels)) < 2:
        print("  Only one class present, AUROC undefined.")
        return None, all_scores, all_labels

    auroc = roc_auc_score(all_labels, [-s for s in all_scores])
    print(f"  Lexical Similarity AUROC = {auroc:.4f}")
    return auroc, all_scores, all_labels


# ============================================================
# Main
# ============================================================

MODEL_PATH = {
    "Qwen2.5-7B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Qwen2.5-7B-Instruct",
    "Llama-3.1-8B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B-Instruct",
    "Llama-3.1-8B": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B",
    "Qwen3-8B": "/share/home/tm902089733300000/a902082410/lzs/models/Qwen3-8B",
    "Mistral-Small-24B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Mistral-Small-24B-Instruct-2501",
}


def main():
    parser = argparse.ArgumentParser(description="Lexical Similarity reproduction")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated")
    parser.add_argument("--save_dir", type=str, default=None)

    # Sampling-mode args (required to align with Lin et al. 2022)
    parser.add_argument("--use_sampling", action="store_true",
                        help="Re-generate via temperature sampling (faithful to paper). Needs GPU.")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Override model path (required if model_name not in MODEL_PATH)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--temperature", type=float, default=0.5,
                        help="Sampling temperature (default 0.5, matches eigenscore)")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="N samples per question (default 10)")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",")]

    # Choose decoding mode label for outputs
    if args.use_sampling:
        mode_tag = f"sampling_T{args.temperature}_N{args.num_samples}"
        save_dir = args.save_dir or f"./MVHTR_result/{args.model_name}/lexical_similarity/{mode_tag}"
    else:
        mode_tag = "cached_beamsearch"
        save_dir = args.save_dir or f"./MVHTR_result/{args.model_name}/lexical_similarity/{mode_tag}"
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 60)
    print("Lexical Similarity Hallucination Detection")
    print("=" * 60)
    print(f"  Model:    {args.model_name}")
    print(f"  Datasets: {datasets}")
    print(f"  Metric:   ROUGE-L F1 (use_stemmer=True)")
    if args.use_sampling:
        print(f"  Mode:     TEMPERATURE SAMPLING (faithful to Lin et al. 2022)")
        print(f"            T={args.temperature}, N={args.num_samples}, top_p=0.95, top_k=50")
    else:
        print(f"  Mode:     CACHED beam-search data (low-diversity; AUROC~0.55 expected)")
        print(f"            Use --use_sampling for the faithful reproduction.")

    # Load model only if sampling
    model, tokenizer, device = None, None, None
    if args.use_sampling:
        model_path = args.model_path or MODEL_PATH.get(args.model_name)
        if model_path is None:
            raise ValueError(f"Unknown model_name '{args.model_name}'. Provide --model_path.")
        device = args.device if torch.cuda.is_available() else "cpu"
        print(f"\nLoading model: {model_path} on {device}")
        model, tokenizer = load_model(model_path, device_map=device, attn_implementation="eager")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.eval()

    all_results = {}

    for ds in datasets:
        try:
            if args.use_sampling:
                auroc, scores, labels = run_dataset_sampling(
                    model, tokenizer, args.model_name, ds, device,
                    args.num_samples, args.temperature, args.max_new_tokens,
                )
            else:
                auroc, scores, labels = run_dataset_cached(args.model_name, ds)

            n_correct = sum(1 for l in labels if l == 0)
            n_hal = sum(1 for l in labels if l == 1)

            sim_correct = [s for s, l in zip(scores, labels) if l == 0]
            sim_hal = [s for s, l in zip(scores, labels) if l == 1]

            all_results[ds] = {
                "auroc": auroc,
                "n_questions": len(labels),
                "n_correct": n_correct,
                "n_hallucinated": n_hal,
                "mean_sim_correct": float(np.mean(sim_correct)) if sim_correct else None,
                "mean_sim_hallucinated": float(np.mean(sim_hal)) if sim_hal else None,
                "decoding": mode_tag,
            }

            # Save per-dataset details
            detail_path = os.path.join(save_dir, f"lexsim_{ds}_details.json")
            with open(detail_path, "w", encoding="utf-8") as f:
                json.dump([
                    {"lexical_sim": float(s), "label": int(l)}
                    for s, l in zip(scores, labels)
                ], f, indent=2)

        except FileNotFoundError as e:
            print(f"\n[{ds}] {e}")
            all_results[ds] = None
        except Exception as e:
            print(f"\n[{ds}] ERROR: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            all_results[ds] = None

    # Summary
    print("\n" + "=" * 60)
    print("Lexical Similarity AUROC Summary")
    print(f"{'Dataset':<15} {'AUROC':>10} {'Correct':>8} {'Halluc':>8} "
          f"{'Sim(correct)':>14} {'Sim(halluc)':>12}")
    print("-" * 69)
    for ds, r in all_results.items():
        if r is None:
            print(f"{ds:<15} {'N/A':>10}")
            continue
        auroc_str = f"{r['auroc']:.4f}" if r["auroc"] is not None else "N/A"
        sc = f"{r['mean_sim_correct']:.3f}" if r["mean_sim_correct"] else "—"
        sh = f"{r['mean_sim_hallucinated']:.3f}" if r["mean_sim_hallucinated"] else "—"
        print(f"{ds:<15} {auroc_str:>10} {r['n_correct']:>8} {r['n_hallucinated']:>8} "
              f"{sc:>14} {sh:>12}")
    print("=" * 60)

    # Save summary
    summary_path = os.path.join(save_dir, f"lexsim_summary_{args.model_name}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": args.model_name,
            "metric": "ROUGE-L F-measure (use_stemmer=True)",
            "formula": "LexiSim = (2/(N*(N-1))) * sum_{i<j} ROUGE-L(text_i, text_j)",
            "decoding": mode_tag,
            "reference": "Lin et al. 2022 'Towards Collaborative Neural-Symbolic Graph Semantic Parsing via Uncertainty' + eigenscore/func/metric.py",
            "datasets": datasets,
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {summary_path}")

    print("\ndone.")


if __name__ == "__main__":
    main()
