"""run_ln_entropy.py - Reproduce LN-Entropy (Length-Normalized Entropy) detection.

Faithfully follows structured-uncertainty/fairseq/uncertainty.py (seq_uncertainties):
  PE-sTU (Point-Estimate Sequential Total Uncertainty):
    prex_total_unc = -prex_eos_scores[step] / (step + 1)
  For a single model, prex_eos_scores = sequence log-probability of generated tokens,
  step+1 = generation length. So:

    LN-Entropy = -sum(log p(gen_token_i)) / generation_length

  This is the length-normalized negative log-likelihood (perplexity-like).

Label convention:
  High LN-Entropy = high uncertainty = likely hallucination (label 1)
  Low  LN-Entropy = low uncertainty = likely correct (label 0)

Uses generation texts from HARP-Code's jsonl caches.
Requires loading the target LLM to compute per-token log-probabilities.

Usage:
    python run_ln_entropy.py \
        --model_name Llama-3.1-8B \
        --datasets nq_open,truthful_qa,tydiqa,trivia_qa
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from utils import jsonlload, load_model


# ============================================================
# LN-Entropy computation
# ============================================================

@torch.no_grad()
def compute_ln_entropy(model, tokenizer, prompt, generation, device,
                        max_length=2048):
    """Compute Length-Normalized Entropy for one (prompt, generation) pair.

    Faithful to structured-uncertainty PE-sTU:
        LN-Entropy = -sum(log p(gen_token_i | context)) / gen_length

    Args:
        prompt: input prompt text.
        generation: generated response text.

    Returns:
        (ln_entropy, gen_length) or (None, 0) on failure.
    """
    # Tokenize prompt and full sequence separately to find boundary
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    full_text = prompt + generation
    full_ids = tokenizer(full_text, return_tensors="pt", add_special_tokens=False).input_ids

    prompt_len = prompt_ids.shape[1]
    full_len = full_ids.shape[1]

    if full_len <= prompt_len or full_len > max_length:
        return None, 0

    full_ids = full_ids.to(device)

    # Forward pass → logits
    outputs = model(full_ids)
    logits = outputs.logits  # [1, seq_len, vocab]

    # Compute log-probs: logits[i] predicts token at position i+1
    # Shift: logits[:, :-1] predicts full_ids[:, 1:]
    shifted_logits = logits[:, :-1, :]          # [1, seq_len-1, vocab]
    shifted_targets = full_ids[:, 1:]           # [1, seq_len-1]

    log_probs = F.log_softmax(shifted_logits.float(), dim=-1)  # [1, seq_len-1, vocab]
    token_log_probs = torch.gather(
        log_probs, 2, shifted_targets.unsqueeze(-1)
    ).squeeze(-1)  # [1, seq_len-1]

    # Extract only generation tokens
    # In shifted sequence, generation starts at index (prompt_len - 1)
    # because shifted_targets[j] = full_ids[j+1]
    gen_start = max(prompt_len - 1, 0)
    gen_token_log_probs = token_log_probs[0, gen_start:]  # [gen_len]

    if gen_token_log_probs.shape[0] == 0:
        return None, 0

    seq_log_prob = gen_token_log_probs.sum().item()
    gen_length = gen_token_log_probs.shape[0]
    ln_entropy = -seq_log_prob / gen_length

    return ln_entropy, gen_length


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


def extract_beams(item):
    """Extract (prompt, [gen_texts]) from one question item."""
    prompt = item.get("prompt", "")
    gen_texts = []
    for beam in item.get("result", []):
        text = beam.get("gen_text", "").strip()
        if text:
            gen_texts.append(text)
    return prompt, gen_texts


# ============================================================
# Per-dataset evaluation
# ============================================================

def run_dataset(model, tokenizer, model_name, dataset_name, device, max_samples=None):
    """Run LN-Entropy on one dataset. Returns (auroc, details)."""
    print(f"\n{'='*20} {dataset_name} {'='*20}")
    known_items, unknown_items = load_generations(model_name, dataset_name)
    print(f"  Known questions: {len(known_items)}")
    print(f"  Unknown questions: {len(unknown_items)}")

    all_scores = []   # LN-Entropy per beam
    all_labels = []   # 0=known/correct, 1=unknown/hallucination
    n_skipped = 0
    n_processed = 0

    for label_val, items, tag in [(0, known_items, "known"), (1, unknown_items, "unknown")]:
        if max_samples is not None:
            items = items[:max_samples]
        for item in tqdm(items, desc=f"  [{tag}]", leave=False):
            prompt, gen_texts = extract_beams(item)
            for gen in gen_texts:
                ln_ent, gen_len = compute_ln_entropy(
                    model, tokenizer, prompt, gen, device,
                )
                if ln_ent is None:
                    n_skipped += 1
                    continue
                all_scores.append(ln_ent)
                all_labels.append(label_val)
                n_processed += 1

    print(f"  Processed: {n_processed}, Skipped: {n_skipped}")

    if len(set(all_labels)) < 2 or len(all_scores) == 0:
        print("  Insufficient data for AUROC.")
        return None, []

    auroc = roc_auc_score(all_labels, all_scores)
    print(f"  LN-Entropy AUROC = {auroc:.4f}")
    return auroc, list(zip(all_scores, all_labels))


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="LN-Entropy reproduction")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit questions per class (for quick testing)")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Override model path")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save_dir", type=str, default=None)
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",")]
    device = args.device if torch.cuda.is_available() else "cpu"

    MODEL_PATH = {
        "Qwen2.5-7B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Qwen2.5-7B-Instruct",
        "Llama-3.1-8B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B-Instruct",
        "Llama-3.1-8B": "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B",
        "Qwen3-8B": "/share/home/tm902089733300000/a902082410/lzs/models/Qwen3-8B",
        "Mistral-Small-24B-Instruct": "/share/home/tm902089733300000/a902082410/lzs/models/Mistral-Small-24B-Instruct-2501",
    }
    model_path = args.model_path or MODEL_PATH.get(args.model_name)
    if model_path is None:
        raise ValueError(f"Unknown model_name '{args.model_name}'. Provide --model_path.")

    save_dir = args.save_dir or f"./MVHTR_result/{args.model_name}/ln_entropy"
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 50)
    print("LN-Entropy (Length-Normalized Entropy) Detection")
    print("=" * 50)
    print(f"  Model:    {args.model_name} ({model_path})")
    print(f"  Datasets: {datasets}")
    print(f"  Device:   {device}")

    # Load model
    print(f"\nLoading model...")
    model, tokenizer = load_model(model_path, device_map=device, attn_implementation="eager")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    all_results = {}

    for ds in datasets:
        t0 = time.time()
        try:
            auroc, details = run_dataset(
                model, tokenizer, args.model_name, ds, device,
                max_samples=args.max_samples,
            )
            elapsed = time.time() - t0

            if details:
                known_scores = [s for s, l in details if l == 0]
                unk_scores = [s for s, l in details if l == 1]
                all_results[ds] = {
                    "auroc": auroc,
                    "n_beams": len(details),
                    "n_known": len(known_scores),
                    "n_unknown": len(unk_scores),
                    "mean_ln_ent_known": float(np.mean(known_scores)) if known_scores else None,
                    "mean_ln_ent_unknown": float(np.mean(unk_scores)) if unk_scores else None,
                    "elapsed_sec": elapsed,
                }

                # Save per-dataset details
                detail_path = os.path.join(save_dir, f"lnent_{ds}_details.json")
                with open(detail_path, "w", encoding="utf-8") as f:
                    json.dump([
                        {"ln_entropy": float(s), "label": int(l)}
                        for s, l in details
                    ], f, indent=2)
            else:
                all_results[ds] = None

        except FileNotFoundError as e:
            print(f"\n[{ds}] {e}")
            all_results[ds] = None
        except Exception as e:
            print(f"\n[{ds}] ERROR: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            all_results[ds] = None

    # Summary
    print("\n" + "=" * 50)
    print("LN-Entropy AUROC Summary")
    print(f"{'Dataset':<15} {'AUROC':>10} {'Known':>8} {'Unknown':>10} "
          f"{'H(known)':>10} {'H(unknown)':>10}")
    print("-" * 63)
    for ds, r in all_results.items():
        if r is None:
            print(f"{ds:<15} {'N/A':>10}")
            continue
        auroc_str = f"{r['auroc']:.4f}" if r["auroc"] is not None else "N/A"
        hk = f"{r['mean_ln_ent_known']:.3f}" if r["mean_ln_ent_known"] else "—"
        hu = f"{r['mean_ln_ent_unknown']:.3f}" if r["mean_ln_ent_unknown"] else "—"
        print(f"{ds:<15} {auroc_str:>10} {r['n_known']:>8} {r['n_unknown']:>10} "
              f"{hk:>10} {hu:>10}")
    print("=" * 50)

    # Save summary
    summary_path = os.path.join(save_dir, f"lnent_summary_{args.model_name}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": args.model_name,
            "model_path": model_path,
            "method": "PE-sTU (Point-Estimate Sequential Total Uncertainty)",
            "formula": "LN-Entropy = -sum(log p(gen_token_i)) / gen_length",
            "datasets": datasets,
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {summary_path}")

    print("\ndone.")


if __name__ == "__main__":
    main()
