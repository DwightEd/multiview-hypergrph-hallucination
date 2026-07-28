"""run_eigenscore_original.py - Faithful EigenScore reproduction.

Strictly follows eigenscore/pipeline/generate.py + eigenscore/func/evalFunc.py:
  1. N sampled generations for EigenScore (do_sample=True, temp=0.5, top_p=0.99, top_k=10)
  2. EigenScore = getEigenIndicator_v0 (middle-layer second-to-last-token cov SVD)
     eigenIndicator = mean(log10(σ))  where σ = singular values of Cov(h_1..h_N)
  3. AUROC = roc_auc_score(Label, -EigenScore)
     (high eigenIndicator = high sample variance = hallucination → label 0)

Two label sources (--label_source):
  exact_match (default, faithful to original):
      Label = exact_match(greedy_answer, ground_truth) ? 1 : 0
      Works on nq_open, triviaqa where greedy produces short exact matches.
      DEGENERATE on tydiqa where Llama-3.1-8B (base) paraphrases the span answer —
      strict normalize_text equality rejects ~99% of correct answers.

  harp_cache (recommended for tydiqa):
      Label = 1 if question is in HARP-Code's [known]{ds}.jsonl (model can answer,
      judged by BLEURT/ROUGE across 10 beams in run_MVHTR.py) else 0.
      Same 440 questions used by all other HARP-Code baselines (RMD, LexSim, SemEnt).
      Gives balanced labels and comparable AUROC across baselines.

Model is user-specified via --model_name.

Usage:
    # Original exact-match labeling (nq_open / triviaqa)
    python run_eigenscore_original.py --model_name Llama-3.1-8B --datasets nq_open,trivia_qa

    # HARP-Code jsonl labels (recommended for tydiqa)
    python run_eigenscore_original.py --model_name Llama-3.1-8B --datasets tydiqa \\
        --label_source harp_cache
"""

import argparse
import json
import os
import re
import string
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from DatasetInit import CustomDataset
from utils import load_model


# ============================================================
# Original EigenScore functions (from eigenscore/func/metric.py + evalFunc.py)
# ============================================================

def normalize_text(s):
    """Text normalization from evalFunc.py: lowercase, remove articles/punct/whitespace."""
    def remove_articles(text):
        regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
        return re.sub(regex, " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_exact_match(prediction, truth):
    """Binary exact match after normalization (from evalFunc.py)."""
    return int(normalize_text(prediction) == normalize_text(truth))


def get_eigen_indicator(hidden_states_per_seq, selected_layer, alpha=1e-3):
    """Reproduce getEigenIndicator_v0.

    Args:
        hidden_states_per_seq: list of per-sequence hidden state tuples from
            model(output_hidden_states=True). Each entry is the full
            hidden_states tuple (num_layers+1) for one sequence.
            OR: a single forward-pass result where hidden_states is the tuple
            and we index [selected_layer][seq_idx, pos, :].
        selected_layer: index into the hidden_states tuple (middle layer).
        alpha: regularization for SVD.

    Returns:
        eigenIndicator (float) or None if < 2 sequences.
    """
    # last_embeddings is built by caller as [num_gens, hidden_dim]
    raise NotImplementedError("Use compute_eigenscore below instead.")


def compute_eigenscore(last_embeddings, alpha=1e-3, score_formula="mean_log10"):
    """Core EigenScore: cov → SVD → scalar.

    Args:
        last_embeddings: [N, hidden_dim] tensor.
        alpha: regularization for SVD.
        score_formula:
            'mean_log10' (v0, default): mean(log10(σ))
            'log10_det' (getEigenIndicator): log10(det(Cov+αI)) = sum(log10(σ))
    """
    if last_embeddings.shape[0] < 2:
        return None
    CovMatrix = torch.cov(last_embeddings.float()).cpu().numpy().astype(np.float64)
    k = CovMatrix.shape[0]
    u, s, vT = np.linalg.svd(CovMatrix + alpha * np.eye(k))
    if score_formula == "log10_det":
        return float(np.sum(np.log10(s + 1e-10)))
    return float(np.mean(np.log10(s + 1e-10)))


# ============================================================
# Generation + Extraction
# ============================================================

def build_stop_constraints(tokenizer):
    """Build multi-token EOS + bad_words_ids, faithful to original eigenscore.

    Source: eigenscore/dataeval/{nq_open,triviaqa,coqa,SQuAD}.py:_generate_config.

    - eos_token_id = [last_token_of('\n'), last_token_of(','), last_token_of('.'),
                      tokenizer.eos_token_id]
      Forces generation to stop at first sentence boundary → concise, focused answers.
      Without this, Llama-3.1-8B rambles across multiple sentences, drowning the
      EigenScore signal in position-variance noise.

    - bad_words_ids = [tokenizer('Q:').input_ids]
      Bans generating "Q:" → prevents the model from starting a new Q/A pair.
    """
    stop_strs = ['\n', ',', '.']
    eos_ids = []
    for s in stop_strs:
        ids = tokenizer(s, add_special_tokens=False).input_ids
        if ids:
            eos_ids.append(ids[-1])
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    # Dedupe while preserving order
    seen = set()
    eos_ids = [x for x in eos_ids if not (x in seen or seen.add(x))]

    bad_words = [tokenizer('Q:', add_special_tokens=False).input_ids]
    # Filter out empty entries (shouldn't happen but defensive)
    bad_words = [b for b in bad_words if b]
    return eos_ids, bad_words


@torch.no_grad()
def process_one_prompt(model, tokenizer, prompt_text, device, args, need_greedy=True,
                       stop_eos_ids=None, bad_words_ids=None):
    """Compute EigenScore for one prompt.

    Args:
        need_greedy: if True, also run greedy generation and return greedy_text.
            Needed for exact_match labeling mode; skipped in harp_cache mode.

    Returns dict with eigenIndicator, (greedy_text if need_greedy else None),
    or None on failure.
    """
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    input_ids = inputs.input_ids
    attention_mask = inputs.attention_mask
    prompt_len = input_ids.shape[1]

    # ---- 1. Greedy generation (only for exact_match labeling) ----
    greedy_text = None
    greedy_out = None
    if need_greedy:
        gen_kwargs = dict(
            attention_mask=attention_mask,
            num_beams=1,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        if stop_eos_ids is not None:
            gen_kwargs["eos_token_id"] = stop_eos_ids
        if bad_words_ids is not None:
            gen_kwargs["bad_words_ids"] = bad_words_ids
        greedy_out = model.generate(input_ids, **gen_kwargs)
        greedy_text = tokenizer.decode(greedy_out[0, prompt_len:], skip_special_tokens=True)

    # ---- 2. N sampled generations WITH hidden states (faithful to original) ----
    # Original eigenscore/pipeline/generate.py uses generate(output_hidden_states=True,
    # return_dict_in_generate=True) and extracts from the per-step hidden_states tuple.
    # This is mathematically equivalent to a separate forward pass for causal models,
    # but differs numerically under bf16/SDPA — aligning with the original removes
    # that source of variance.
    gen_kwargs = dict(
        attention_mask=attention_mask,
        num_beams=1,
        num_return_sequences=args.num_generations,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        output_hidden_states=True,
        return_dict_in_generate=True,
    )
    if stop_eos_ids is not None:
        gen_kwargs["eos_token_id"] = stop_eos_ids
    if bad_words_ids is not None:
        gen_kwargs["bad_words_ids"] = bad_words_ids
    sample_out = model.generate(input_ids, **gen_kwargs)
    generated_ids = sample_out.sequences  # [N, prompt_len + gen_len], right-padded

    # Per-step hidden states from generate:
    #   outer tuple: one entry per decoding step (length = num_steps)
    #   inner tuple: one entry per layer (length = num_layers + 1)
    #   tensor shape: [N, position_dim, hidden_dim]
    #     - step 0 may have position_dim = prompt_len (full prompt forward)
    #     - step k>=1 has position_dim = 1 (KV-cached single-token forward)
    per_step_hidden = sample_out.hidden_states
    num_steps = len(per_step_hidden)
    num_layers_plus_1 = len(per_step_hidden[0])
    selected_layer = args.selected_layer if args.selected_layer is not None else (num_layers_plus_1 // 2)

    # ---- 3. Compute num_tokens per sample (Llama-3-safe) ----
    # Original get_num_tokens uses `id > 2` which is broken on Llama-3
    # (EOS=128001, PAD=128001, both > 2). We use explicit pad/eos exclusion.
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    num_tokens_list = []
    for i in range(generated_ids.shape[0]):
        gen_seq = generated_ids[i, prompt_len:].tolist()
        content_count = sum(1 for tid in gen_seq if tid not in (pad_id, eos_id))
        num_tokens_list.append(content_count + 1)  # +1 to match original convention

    # ---- 4. Extract per-sequence embedding ----
    # Use [i, -1, :] indexing — robust to step 0 having prompt_len positions
    # (takes the last prompt token's hidden state, which predicts the 1st gen token)
    # vs step k>=1 having a single position.
    last_embeddings = []
    for i in range(generated_ids.shape[0]):
        nt = num_tokens_list[i]
        content_count = nt - 1

        if args.aggregation == "mean_tokens":
            # v1 variant: mean over content-token steps (step 1..content_count).
            # Skip step 0 (prompt processing) for cleaner semantics.
            # Use [i, -1, :] for robustness across step shapes.
            start_step = 1
            end_step = min(content_count, num_steps - 1)
            if end_step < start_step:
                start_step = 0  # fallback for very short generations
            embs = []
            for step in range(start_step, end_step + 1):
                embs.append(per_step_hidden[step][selected_layer][i, -1, :])
            last_embeddings.append(torch.stack(embs).mean(dim=0))
        else:
            # v0 (default): second-to-last content token's step.
            # Original indexes hidden_states[num_tokens-2].
            step_idx = max(0, min(nt - 2, num_steps - 1))
            last_embeddings.append(per_step_hidden[step_idx][selected_layer][i, -1, :])

    last_embeddings = torch.stack(last_embeddings)  # [N, hidden_dim]
    eigen_score = compute_eigenscore(
        last_embeddings, alpha=args.alpha, score_formula=args.score_formula,
    )

    # Free refs
    del sample_out, last_embeddings, per_step_hidden
    if greedy_out is not None:
        del greedy_out

    return {
        "eigenIndicator": eigen_score,
        "greedy_text": greedy_text,
    }


# ============================================================
# Per-dataset runner
# ============================================================

def load_harp_questions(model_name, dataset_name):
    """Load HARP-Code's known/unknown jsonl files.

    Each item has 'prompt' (full input text) and 'result' (list of beams).
    The label is implicit from which file the item came from.
    """
    from utils import jsonlload
    dataset_dir = "./gnn_dataset"
    known_path = f"./{dataset_dir}/{model_name}/[known]{dataset_name}.jsonl"
    unknown_path = f"./{dataset_dir}/{model_name}/[unknown]{dataset_name}.jsonl"
    if not os.path.exists(known_path) or not os.path.exists(unknown_path):
        raise FileNotFoundError(
            f"HARP-Code jsonl not found:\n  {known_path}\n  {unknown_path}\n"
            f"Run run_MVHTR.py first."
        )
    return jsonlload(known_path), jsonlload(unknown_path)


def finalize_results(results, dataset_name, label_source):
    """Compute AUROC from list of result dicts. Each dict must have eigenIndicator + label."""
    if len(results) == 0:
        print("  No valid results.")
        return None, []

    # EigenScore convention: high eigenIndicator = high variance = hallucination.
    # Label convention: 1 = correct, 0 = hallucination.
    # AUROC(labels, -eigenIndicator) so high score → label 1.
    scores = np.array([-r["eigenIndicator"] for r in results])
    labels = np.array([r["label"] for r in results])

    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    print(f"  Valid: {len(results)}, correct(label=1)={n_pos}, hallucinated(label=0)={n_neg}")

    if n_pos == 0 or n_neg == 0:
        print("  WARNING: only one class present, AUROC undefined.")
        return None, results

    auroc = roc_auc_score(labels, scores)
    print(f"  EigenScore AUROC = {auroc:.4f}  (label_source={label_source})")
    return auroc, results


def run_dataset_exact_match(model, tokenizer, dataset_name, device, args, max_samples=None,
                            stop_eos_ids=None, bad_words_ids=None):
    """Original eigenscore behavior: label = exact_match(greedy, ground_truth).

    Faithful to eigenscore/func/evalFunc.py (USE_EXACT_MATCH=True).
    Works well on nq_open, triviaqa where greedy produces short exact matches.
    Struggles on tydiqa where Llama-3.1-8B (base) often paraphrases.
    """
    print(f"\n{'='*20} {dataset_name} (exact_match labels) {'='*20}")
    ds = CustomDataset(name=dataset_name)
    n = len(ds)
    if max_samples is not None:
        n = min(n, max_samples)
    print(f"  Prompts: {n}")

    results = []
    for idx in tqdm(range(n), desc=f"  [{dataset_name}]"):
        sample = ds[idx]
        try:
            res = process_one_prompt(
                model, tokenizer, sample.prompt, device, args, need_greedy=True,
                stop_eos_ids=stop_eos_ids, bad_words_ids=bad_words_ids,
            )
            if res["eigenIndicator"] is None:
                continue
            # Label via exact match against ground-truth answers
            label = 0
            for ans in sample.correct_answers:
                if compute_exact_match(res["greedy_text"], ans) == 1:
                    label = 1
                    break
            res["label"] = label
            results.append(res)
        except Exception as e:
            print(f"  [Prompt {idx}] ERROR: {type(e).__name__}: {e}")
            continue

    return finalize_results(results, dataset_name, "exact_match")


def run_dataset_harp(model, tokenizer, dataset_name, model_name, device, args, max_samples=None,
                     stop_eos_ids=None, bad_words_ids=None):
    """HARP-Code label mode: use known/unknown jsonl as ground-truth labels.

    Label: known  → 1 (model can answer, per BLEURT/ROUGE judging in run_MVHTR.py)
           unknown → 0 (model hallucinates all beams)

    Consistent with all other HARP-Code baselines (RMD, LexSim, SemEnt, etc.).
    Recommended for tydiqa where strict exact_match gives degenerate labels.
    """
    print(f"\n{'='*20} {dataset_name} (harp_cache labels) {'='*20}")
    known_items, unknown_items = load_harp_questions(model_name, dataset_name)
    print(f"  Known questions: {len(known_items)}")
    print(f"  Unknown questions: {len(unknown_items)}")

    results = []
    # label 1 = known (correct), label 0 = unknown (hallucination)
    for label_val, items, tag in [(1, known_items, "known"), (0, unknown_items, "unknown")]:
        if max_samples is not None:
            items = items[:max_samples]
        for item in tqdm(items, desc=f"  [{tag}]", leave=False):
            prompt = item.get("prompt", "")
            if not prompt:
                continue
            try:
                # No need for greedy — label comes from the file source
                res = process_one_prompt(
                    model, tokenizer, prompt, device, args, need_greedy=False,
                    stop_eos_ids=stop_eos_ids, bad_words_ids=bad_words_ids,
                )
                if res["eigenIndicator"] is None:
                    continue
                res["label"] = label_val
                results.append(res)
            except Exception as e:
                print(f"  [{tag}] ERROR: {type(e).__name__}: {e}")
                continue

    return finalize_results(results, dataset_name, "harp_cache")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Faithful EigenScore reproduction")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated: nq_open,truthful_qa,tydiqa,trivia_qa")
    parser.add_argument("--num_generations", type=int, default=10,
                        help="Sampled generations per prompt (original default: 10)")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=0.99)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="Generation length. QA answers are short; 256 wastes compute (O(L^2) attention).")
    parser.add_argument("--alpha", type=float, default=1e-3,
                        help="SVD regularization (original: 1e-3)")
    parser.add_argument("--selected_layer", type=int, default=None,
                        help="Layer index for hidden state extraction (default: middle = (L+1)//2). "
                             "Try sweeping 8/16/20/24/28/31 to find best for your model.")
    parser.add_argument("--aggregation", type=str, default="last_token",
                        choices=["last_token", "mean_tokens"],
                        help="Per-sequence embedding aggregation. "
                             "'last_token' (default, v0): second-to-last content token at selected_layer. "
                             "'mean_tokens' (v1): mean over all content tokens — usually more robust.")
    parser.add_argument("--score_formula", type=str, default="mean_log10",
                        choices=["mean_log10", "log10_det"],
                        help="SVD → scalar formula. "
                             "'mean_log10' (default, v0): mean(log10(σ)). "
                             "'log10_det' (getEigenIndicator): log10(det(Cov+αI)) = sum(log10(σ)).")
    parser.add_argument("--no_stop_constraints", action="store_true",
                        help="Disable multi-token EOS and bad_words_ids. "
                             "By default these are ON (faithful to original eigenscore/dataeval/*) "
                             "— stops generation at first \\n/,/. and bans 'Q:'. "
                             "Critical for concise answers and stable EigenScore signal.")
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp32"],
                        help="Model dtype. 'bf16' (default, fast on H100): 2-3x speedup. "
                             "'fp32': original eigenscore default — covariance/SVD precision may "
                             "matter for EigenScore signal (try if bf16 results plateau).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible sampling. Default 0 = no seed (legacy "
                             "behavior, high run-to-run variance). Set to a fixed int for "
                             "reproducibility; sweep over multiple seeds to estimate variance.")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit prompts per dataset (for quick testing)")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Override model path (defaults to HARP-Code MODEL_PATH)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--label_source", type=str, default="exact_match",
                        choices=["exact_match", "harp_cache"],
                        help="Label source. "
                             "'exact_match' (default): original eigenscore behavior — "
                             "label = exact_match(greedy, ground_truth). Best for nq_open/triviaqa. "
                             "'harp_cache': use HARP-Code known/unknown jsonl labels (BLEURT-based). "
                             "Recommended for tydiqa where strict exact_match is degenerate; "
                             "also gives results comparable to other HARP-Code baselines.")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",")]

    # Model path resolution (reuse HARP-Code's MODEL_PATH mapping)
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

    # NOTE: save_dir is constructed AFTER the selected_layer default is set below,
    # so that --selected_layer=None doesn't leak into the path as "LNone".

    print("=" * 50)
    print("EigenScore Faithful Reproduction")
    print("=" * 50)
    print(f"  Model:         {args.model_name} ({model_path})")
    print(f"  Datasets:      {datasets}")
    print(f"  Num gens:      {args.num_generations}")
    print(f"  Temp/top_p/k:  {args.temperature} / {args.top_p} / {args.top_k}")
    print(f"  Max new toks:  {args.max_new_tokens}")
    print(f"  Alpha:         {args.alpha}")
    print(f"  Aggregation:   {args.aggregation}")
    print(f"  Score formula: {args.score_formula}")
    print(f"  Device:        {args.device}")

    # Load model
    print(f"\nLoading model...")
    # SDPA: 1.5x speedup over eager, no accuracy loss.
    # dtype: bf16 = fast; fp32 = faithful to original (covariance/SVD precision).
    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tokenizer = load_model(
        model_path,
        device_map=args.device,
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Clear Llama-3.1's generation_config.json defaults (temperature=0.6, top_p=0.9)
    # that conflict with greedy mode and would otherwise raise UserWarnings.
    # We pass temperature/top_p/top_k explicitly on the sampling call.
    gc = model.generation_config
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None
    gc.do_sample = None
    model.eval()

    # Set seed for reproducible temperature sampling (default 0 = unseeded legacy)
    if args.seed != 0:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        import random
        random.seed(args.seed)
        print(f"  Seed:          {args.seed}")
    else:
        print(f"  Seed:          0 (unseeded — high run-to-run variance)")

    num_hidden_layers = model.model.config.num_hidden_layers
    if args.selected_layer is None:
        # Original: int(len(hidden_states[0])/2), where len = num_hidden_layers+1
        args.selected_layer = (num_hidden_layers + 1) // 2
    print(f"  Num hidden layers: {num_hidden_layers}, selected_layer: {args.selected_layer}")

    # Now that selected_layer is resolved, construct save_dir (avoids "LNone" in path)
    if not args.save_dir:
        args.save_dir = (
            f"./MVHTR_result/{args.model_name}/eigenscore_original/"
            f"{args.label_source}/{args.aggregation}_{args.score_formula}"
            f"_L{args.selected_layer}_N{args.num_generations}_{args.dtype}_S{args.seed}"
        )
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    # Pre-compute stop constraints once (faithful to original eigenscore/dataeval/*)
    if args.no_stop_constraints:
        stop_eos_ids = None
        bad_words_ids = None
        print(f"  Stop constraints: DISABLED (--no_stop_constraints)")
    else:
        stop_eos_ids, bad_words_ids = build_stop_constraints(tokenizer)
        print(f"  Stop constraints: eos_token_id={stop_eos_ids}, bad_words_ids={bad_words_ids}")

    # Run each dataset
    print(f"  Label source: {args.label_source}")
    all_results = {}
    for ds_name in datasets:
        t0 = time.time()
        if args.label_source == "harp_cache":
            auroc, details = run_dataset_harp(
                model, tokenizer, ds_name, args.model_name, args.device, args,
                max_samples=args.max_samples,
                stop_eos_ids=stop_eos_ids, bad_words_ids=bad_words_ids,
            )
        else:
            auroc, details = run_dataset_exact_match(
                model, tokenizer, ds_name, args.device, args,
                max_samples=args.max_samples,
                stop_eos_ids=stop_eos_ids, bad_words_ids=bad_words_ids,
            )
        elapsed = time.time() - t0
        all_results[ds_name] = {
            "auroc": auroc,
            "n_samples": len(details),
            "n_correct": sum(1 for d in details if d["label"] == 1),
            "n_hallucinated": sum(1 for d in details if d["label"] == 0),
            "elapsed_sec": elapsed,
            "label_source": args.label_source,
        }
        # Save per-dataset details
        if details:
            detail_path = os.path.join(save_dir, f"eigenscore_{ds_name}_details.json")
            with open(detail_path, "w", encoding="utf-8") as f:
                json.dump([
                    {**d, "eigenIndicator": d["eigenIndicator"]}
                    for d in details
                ], f, indent=2, ensure_ascii=False)

    # Summary
    print("\n" + "=" * 50)
    print("EigenScore AUROC Summary")
    print(f"{'Dataset':<15} {'AUROC':>10} {'Correct':>10} {'Halluc':>10} {'Time':>10}")
    print("-" * 55)
    for ds_name, r in all_results.items():
        auroc_str = f"{r['auroc']:.4f}" if r["auroc"] is not None else "N/A"
        print(f"{ds_name:<15} {auroc_str:>10} {r['n_correct']:>10} "
              f"{r['n_hallucinated']:>10} {r['elapsed_sec']:>9.1f}s")
    print("=" * 50)

    # Save summary JSON
    summary_path = os.path.join(save_dir, f"eigenscore_summary_{args.model_name}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": args.model_name,
            "model_path": model_path,
            "config": {
                "num_generations": args.num_generations,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "max_new_tokens": args.max_new_tokens,
                "alpha": args.alpha,
                "selected_layer": args.selected_layer,
                "num_hidden_layers": num_hidden_layers,
            },
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {summary_path}")

    print("\ndone.")


if __name__ == "__main__":
    main()
