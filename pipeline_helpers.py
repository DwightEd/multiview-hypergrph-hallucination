"""Small dependency-free helpers shared by the experiment pipeline."""

import random


def tokenize_prompt_and_answer(tokenizer, prompt: str, answer: str):
    """Tokenize prompt and answer separately so response masking is correct."""
    if not answer.strip():
        raise ValueError("Cannot extract features for an empty generated answer.")

    prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
    answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
    return prompt_ids, answer_ids


def split_grouped_indices(question_ids, train_ratio: float, random_seed: int):
    """Split response indices while keeping every question in one split."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be strictly between 0 and 1.")

    unique_question_ids = sorted(set(question_ids))
    if len(unique_question_ids) < 3:
        raise ValueError(
            "At least three known questions are required for "
            "train/validation/test splitting."
        )

    rng = random.Random(random_seed)
    rng.shuffle(unique_question_ids)
    train_question_count = min(
        max(2, int(len(unique_question_ids) * train_ratio)),
        len(unique_question_ids) - 1,
    )
    provisional_train_questions = unique_question_ids[:train_question_count]
    test_questions = set(unique_question_ids[train_question_count:])

    rng.shuffle(provisional_train_questions)
    val_question_count = min(
        max(1, int(len(provisional_train_questions) * 0.1)),
        len(provisional_train_questions) - 1,
    )
    val_questions = set(provisional_train_questions[:val_question_count])
    train_questions = set(provisional_train_questions[val_question_count:])

    return {
        "train": [
            i for i, qid in enumerate(question_ids) if qid in train_questions
        ],
        "val": [
            i for i, qid in enumerate(question_ids) if qid in val_questions
        ],
        "test_known": [
            i for i, qid in enumerate(question_ids) if qid in test_questions
        ],
    }
