"""SQuAD-style token F1 and exact match scoring for Faroese FoQA."""

from __future__ import annotations

import string
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any

_PUNCT_TABLE = str.maketrans("", "", string.punctuation + "„“”‘’«»–—…")


def normalize_answer(text: str) -> str:
    """Normalize Faroese QA answers without English-specific article stripping."""
    normalized = unicodedata.normalize("NFC", text).lower()
    normalized = normalized.translate(_PUNCT_TABLE)
    return " ".join(normalized.split())


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Return 1.0 when normalized prediction equals ground truth, else 0.0."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def f1_score(prediction: str, ground_truth: str) -> float:
    """Compute SQuAD v1.1 token-level F1 between prediction and ground truth."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def process_results(doc: dict[str, Any], results: Sequence[str]) -> dict[str, float]:
    """Score FoQA prediction against all reference answer spans."""
    prediction = str(results[0]).strip() if results else ""
    raw_answers = doc.get("answers", {})
    gold_texts = raw_answers.get("text", []) if isinstance(raw_answers, dict) else []
    gold_list = [str(ans) for ans in gold_texts if str(ans).strip()]
    if not gold_list:
        return {"f1": 0.0, "exact_match": 0.0}
    return {
        "f1": max(f1_score(prediction, gold) for gold in gold_list),
        "exact_match": max(exact_match_score(prediction, gold) for gold in gold_list),
    }
