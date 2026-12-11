"""Dataset preparation and candidate-loglikelihood scoring for Faroese FoSent."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Sequence
from typing import Any

import datasets
from sklearn.metrics import matthews_corrcoef

REPO_ID = "hafsteinn/faroese_sentiment_analysis"
FO_LABELS: tuple[str, ...] = ("positivt", "neutralt", "negativt")
EN_TO_FO: dict[str, str] = {
    "positive": "positivt",
    "neutral": "neutralt",
    "negative": "negativt",
}
MIN_CHARS = 5
MAX_CHARS = 5000
VAL_ARTICLES = 16
TRAIN_ARTICLES = 32
SPLIT_SEED = 4242


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def merge_labels(label_1: Any, label_2: Any) -> str | None:
    """Merge two annotator sentiment scores (-1, 0, 1) into a single label.

    Follows the FoSent / EuroEval merging rule:
      - If one label is missing, keep the other.
      - If both are missing, drop the item.
      - If both agree, keep that label.
      - If adjacent (-1/0 or 0/1), keep the more extreme label.
      - If opposite (-1/1), drop the item.
    """
    labels = ("negative", "neutral", "positive")
    m1 = _is_missing(label_1)
    m2 = _is_missing(label_2)
    if m1 and m2:
        return None
    if m1:
        return labels[int(float(label_2)) + 1]
    if m2:
        return labels[int(float(label_1)) + 1]

    v1 = int(float(label_1))
    v2 = int(float(label_2))
    if v1 == v2:
        return labels[v1 + 1]
    if abs(v1 - v2) == 1:
        return "positive" if max(v1, v2) == 1 else "negative"
    return None


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_fosent_splits(
    raw_rows: Sequence[dict[str, Any]],
) -> dict[str, datasets.Dataset]:
    """Build deterministic, article-grouped train/validation/test splits.

    Each news article and its selected sentence(s) stay inside the same split
    so no sentence leaks across article splits. Article IDs are sorted before
    shuffling with ``SPLIT_SEED`` for platform-independent reproducibility.
    """
    news_by_id: dict[str, dict[str, str]] = {}
    sentences_by_id: dict[str, dict[str, str]] = {}

    for row in raw_rows:
        news_text = row.get("News article")
        if not isinstance(news_text, str) or not news_text.strip():
            continue
        news_id = _text_hash(news_text)

        if news_id not in news_by_id:
            merged_news = merge_labels(
                row.get("News label - Annotator 1"),
                row.get("News label - Annotator 2"),
            )
            if merged_news is not None:
                news_by_id[news_id] = {
                    "news_id": news_id,
                    "text": news_text,
                    "label": merged_news,
                    "label_fo": EN_TO_FO[merged_news],
                }

        sent_text = row.get("Selected Sentence")
        if isinstance(sent_text, str) and sent_text.strip():
            sent_id = _text_hash(sent_text)
            if sent_id not in sentences_by_id:
                merged_sent = merge_labels(
                    row.get("Sentence label - Annotator 1"),
                    row.get("Sentence label - Annotator 2"),
                )
                if merged_sent is not None:
                    sentences_by_id[sent_id] = {
                        "news_id": news_id,
                        "text": sent_text,
                        "label": merged_sent,
                        "label_fo": EN_TO_FO[merged_sent],
                    }

    all_news_ids = sorted(
        set(news_by_id.keys()) | {s["news_id"] for s in sentences_by_id.values()}
    )
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(all_news_ids)

    val_ids = set(all_news_ids[:VAL_ARTICLES])
    train_ids = set(all_news_ids[VAL_ARTICLES : VAL_ARTICLES + TRAIN_ARTICLES])
    test_ids = set(all_news_ids[VAL_ARTICLES + TRAIN_ARTICLES :])

    def _collect(article_ids: set[str], seed_offset: int) -> datasets.Dataset:
        items = [
            {"text": r["text"], "label": r["label"], "label_fo": r["label_fo"]}
            for r in news_by_id.values()
            if r["news_id"] in article_ids and MIN_CHARS <= len(r["text"]) <= MAX_CHARS
        ]
        items.extend(
            {"text": r["text"], "label": r["label"], "label_fo": r["label_fo"]}
            for r in sentences_by_id.values()
            if r["news_id"] in article_ids and MIN_CHARS <= len(r["text"]) <= MAX_CHARS
        )
        split_rng = random.Random(SPLIT_SEED + seed_offset)
        split_rng.shuffle(items)
        return datasets.Dataset.from_list(items)

    return {
        "train": _collect(train_ids, 1),
        "validation": _collect(val_ids, 2),
        "test": _collect(test_ids, 3),
    }


def load_fosent(**kwargs: Any) -> dict[str, datasets.Dataset]:
    """Load and deterministically split ``hafsteinn/faroese_sentiment_analysis``."""
    repo_id = str(kwargs.get("dataset_path") or REPO_ID)
    raw = datasets.load_dataset(repo_id, split="train")
    return build_fosent_splits(list(raw))


def process_results(
    doc: dict[str, Any], results: Sequence[tuple[float, bool]]
) -> dict[str, Any]:
    """Score 3-class sentiment via unnormalized candidate log-likelihood."""
    lls = [float(ll) for ll, _ in results]
    pred = max(range(len(lls)), key=lambda i: lls[i])
    gold = FO_LABELS.index(doc["label_fo"])
    return {
        "acc": 1.0 if pred == gold else 0.0,
        "mcc": (gold, pred),
        "macro_f1": (gold, pred),
    }


def mcc_agg(items: Sequence[tuple[int, int]]) -> float:
    """Compute Matthews correlation coefficient across all predictions."""
    if not items:
        return 0.0
    golds = [g for g, _ in items]
    preds = [p for _, p in items]
    return float(matthews_corrcoef(golds, preds))


def macro_f1_agg(items: Sequence[tuple[int, int]]) -> float:
    """Compute unweighted macro F1 across the 3 sentiment classes."""
    tp: Counter[int] = Counter()
    fp: Counter[int] = Counter()
    fn: Counter[int] = Counter()
    for gold, pred in items:
        if gold == pred:
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1
    f1s: list[float] = []
    for c in range(len(FO_LABELS)):
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s.append((2.0 * tp[c] / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)
