"""
Helpers for the v2 Colab notebook (finetuning/colab_finetune_v2.ipynb).

Kept as a normal module, not written inline in the notebook, so the exact code the notebook
runs is also what tests/unit/test_colab_helpers.py tests on a CPU. finetuning/
build_colab_notebook.py embeds this file (and dataset_validation.py) into the notebook
verbatim.

Two jobs:
  - build_example(): tokenise one dataset row for training with the loss on the assistant's
    reply ONLY. v2 prompts are ~700 tokens (policy text + order details) and the answer ~100;
    training on the whole sequence would spend most of the learning signal on text the model
    is always given at inference. Prompt tokens get label -100, which the loss ignores.
  - evaluate_generations(): score a model's replies on held-out rows using the same validators
    that filtered the dataset (language, every number grounded in the prompt, order-handling
    behaviour), plus token-level F1 against the teacher's reply.

This deliberately does not use trl's SFTTrainer: its chat-template and completion-only-loss
handling has changed shape between versions, and it is not possible to test it without a GPU.
Tokenising and masking here is plain Python over any tokenizer with the Hugging Face API.
"""
from __future__ import annotations

import re
from collections import Counter

try:  # inside the repo
    from finetuning import dataset_validation as dv
except ImportError:  # inside Colab, where both files are written to the working directory
    import dataset_validation as dv

EOT = "<|eot_id|>"  # Llama 3's end-of-turn token: the model must learn to emit it, or it never stops


def build_example(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """messages = [system, user, assistant]. Returns input_ids / attention_mask / labels with
    the loss on the assistant reply (and its end-of-turn token) only, or None if the whole
    example is longer than max_len. Over-long rows are dropped, not truncated: cutting an
    example mid-answer would teach the model to stop mid-sentence."""
    prompt_ids = tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True, tokenize=True)
    answer_ids = tokenizer(messages[2]["content"] + EOT, add_special_tokens=False)["input_ids"]
    input_ids = list(prompt_ids) + list(answer_ids)
    if len(input_ids) > max_len:
        return None
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + list(answer_ids),
    }


def build_dataset_rows(tokenizer, entries: list[dict], max_len: int) -> tuple[list[dict], int]:
    rows, dropped = [], 0
    for entry in entries:
        row = build_example(tokenizer, entry["messages"], max_len)
        if row is None:
            dropped += 1
        else:
            rows.append(row)
    return rows, dropped


_WORD_RE = re.compile(r"[\wऀ-ॿ]+")  # \w alone skips Devanagari vowel signs


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = _WORD_RE.findall(prediction.lower()), _WORD_RE.findall(reference.lower())
    if not pred or not ref:
        return 0.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def evaluate_generations(entries: list[dict], generations: list[str]) -> dict:
    """entries are rows of test.jsonl; generations[i] is the model's reply to entries[i]."""
    n = len(entries)
    errors, warnings, any_error, f1s, words = Counter(), Counter(), 0, [], []
    for entry, text in zip(entries, generations):
        candidate = {
            **entry,
            "answer": text,
            "messages": [entry["messages"][0], entry["messages"][1], {"role": "assistant", "content": text}],
        }
        verdict = dv.validate_entry(candidate)
        any_error += bool(verdict.errors)
        for err in verdict.errors:
            errors[err.split(":")[0]] += 1
        for warn in verdict.warnings:
            warnings[warn] += 1
        f1s.append(token_f1(text, entry["answer"]))
        words.append(len(text.split()))
    return {
        "n": n,
        "valid_rate": 1 - any_error / n if n else None,
        "error_counts": dict(errors),
        "warning_counts": dict(warnings),
        "mean_token_f1_vs_teacher": sum(f1s) / n if n else None,
        "mean_words": sum(words) / n if n else None,
    }
