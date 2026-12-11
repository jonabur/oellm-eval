"""Class-balanced sampler and metrics for Faroese SIB-200 7-shot v2 (native Faroese MCF)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from lm_eval.api.samplers import ContextSampler

CATEGORIES: tuple[str, ...] = (
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
)

FO_LABELS: tuple[str, ...] = (
    "vísindi/tøkni",
    "ferðavinna",
    "politikkur",
    "ítróttur",
    "heilsa",
    "undirhald",
    "landafrøði",
)

CATEGORY_TO_FO: dict[str, str] = dict(zip(CATEGORIES, FO_LABELS, strict=True))


class BalancedSIB200Sampler(ContextSampler):
    """Sample an exact class-balanced few-shot set from the SIB-200 train split.

    For ``n == 0``, returns an empty list (zero-shot). For positive ``n``
    (must be a multiple of 7), selects ``n // 7`` demonstrations per topic
    category using ``self.rnd`` and shuffles their order per evaluation
    document so no single topic sits permanently in the final recency slot.
    """

    def sample(
        self,
        n: int,
        eval_doc: dict[str, Any] | None = None,
        df: Sequence[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Sequence[dict[str, Any]]:
        if n == 0:
            return []
        if df is not None:
            self.df = df
        if not self.df:
            raise ValueError("No documents available for BalancedSIB200Sampler.")
        num_classes = len(CATEGORIES)
        if n % num_classes != 0:
            raise ValueError(
                f"BalancedSIB200Sampler requires n to be a multiple of {num_classes}, got {n}."
            )
        per_class = n // num_classes
        by_cat: dict[str, list[dict[str, Any]]] = {cat: [] for cat in CATEGORIES}
        for doc in self.fewshot_docs():
            if eval_doc is not None and doc == eval_doc:
                continue
            cat = doc.get("category")
            if cat in by_cat:
                by_cat[cat].append(doc)

        chosen: list[dict[str, Any]] = []
        for cat in CATEGORIES:
            pool = by_cat[cat]
            if len(pool) < per_class:
                raise ValueError(
                    f"Not enough training docs for category {cat!r}: "
                    f"needed {per_class}, found {len(pool)}."
                )
            chosen.extend(self.rnd.sample(pool, per_class))
        self.rnd.shuffle(chosen)
        return chosen


def process_results(
    doc: dict[str, Any], results: Sequence[tuple[float, bool]]
) -> dict[str, Any]:
    """Score multiple-choice log-likelihood predictions without length bias."""
    lls = [float(ll) for ll, _ in results]
    pred = max(range(len(lls)), key=lambda i: lls[i])
    gold = CATEGORIES.index(doc["category"])
    return {
        "acc": 1.0 if pred == gold else 0.0,
        "macro_f1": (gold, pred),
        "weighted_f1": (gold, pred),
    }


def _per_class_f1(
    items: Sequence[tuple[int, int]],
) -> tuple[list[float], list[int]]:
    num_classes = len(CATEGORIES)
    tp: Counter[int] = Counter()
    fp: Counter[int] = Counter()
    fn: Counter[int] = Counter()
    support: Counter[int] = Counter()
    for gold, pred in items:
        support[gold] += 1
        if gold == pred:
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1
    f1s: list[float] = []
    supports: list[int] = []
    for c in range(num_classes):
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s.append((2.0 * tp[c] / denom) if denom > 0 else 0.0)
        supports.append(support[c])
    return f1s, supports


def macro_f1_agg(items: Sequence[tuple[int, int]]) -> float:
    """Compute unweighted macro-averaged F1 across all 7 SIB-200 categories."""
    f1s, _ = _per_class_f1(items)
    return sum(f1s) / len(f1s)


def weighted_f1_agg(items: Sequence[tuple[int, int]]) -> float:
    """Compute support-weighted F1 across all 7 SIB-200 categories."""
    f1s, supports = _per_class_f1(items)
    total = sum(supports)
    if total == 0:
        return 0.0
    return sum(f * s for f, s in zip(f1s, supports, strict=True)) / total
