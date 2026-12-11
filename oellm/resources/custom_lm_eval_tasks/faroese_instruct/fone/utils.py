"""Dataset preparation and contiguous-span BIO scoring for Faroese NER (FoNE)."""

from __future__ import annotations

import json
import random
import string
from collections.abc import Callable, Sequence
from typing import Any

import datasets

REPO_ID = "vesteinn/sosialurin-faroese-ner"
PARQUET_REVISION = "refs/convert/parquet"
SPLIT_SEED = 4242
TRAIN_SIZE = 1024
VAL_SIZE = 256
TEST_SIZE = 2048

# Map original 17 FoNE NER tag IDs to CoNLL-2003 4-class BIO (dropping Date/Money/Percent/Time).
NER_ID_TO_BIO: dict[int, str] = {
    0: "O",  # B-Date
    1: "B-LOC",
    2: "B-MISC",
    3: "O",  # B-Money
    4: "B-ORG",
    5: "O",  # B-Percent
    6: "B-PER",
    7: "O",  # B-Time
    8: "O",  # I-Date
    9: "I-LOC",
    10: "I-MISC",
    11: "O",  # I-Money
    12: "I-ORG",
    13: "O",  # I-Percent
    14: "I-PER",
    15: "O",  # I-Time
    16: "O",
}

FO_KEY_TO_TAG: dict[str, str] = {
    "persónur": "PER",
    "staður": "LOC",
    "felagsskapur": "ORG",
    "ymiskt": "MISC",
}

_PROMPT_TEMPLATE = (
    "Setningur: {text}\n\n"
    "Finn nevndu eindirnar í setninginum. Tú skalt lata hetta aftur sum eina JSON "
    "orðabók við lyklunum 'persónur', 'staður', 'felagsskapur' og 'ymiskt'. "
    "Virðini skulu vera ein listi av nevndu eindunum av tí slagnum, júst sum tær "
    "standa í setninginum."
)


def repair_bio_tags(tags: Sequence[str]) -> list[str]:
    """Promote orphan ``I-X`` tags (not preceded by ``B-X``/``I-X``) to ``B-X``."""
    repaired = list(tags)
    for idx, tag in enumerate(repaired):
        if tag.startswith("I-"):
            entity_type = tag[2:]
            prev = repaired[idx - 1] if idx > 0 else "O"
            if prev not in {f"B-{entity_type}", f"I-{entity_type}"}:
                repaired[idx] = f"B-{entity_type}"
    return repaired


def _weighted_sample_indices(
    indices: list[int], weights: dict[int, float], n: int, rng: random.Random
) -> list[int]:
    """Weighted sampling without replacement (deterministic stdlib implementation)."""
    if n > len(indices):
        raise ValueError(f"Requested {n} rows from pool of {len(indices)}.")
    # Efraimidis-Spirakis key: u^(1/w); top-n keys form an exact weighted sample without replacement.
    scored = sorted(
        indices,
        key=lambda idx: rng.random() ** (1.0 / weights[idx]),
        reverse=True,
    )
    return scored[:n]


def build_fone_splits(
    raw_rows: Sequence[dict[str, Any]],
    *,
    train_size: int = TRAIN_SIZE,
    val_size: int = VAL_SIZE,
    test_size: int = TEST_SIZE,
) -> dict[str, datasets.Dataset]:
    """Convert raw FoNE rows to CoNLL-4 BIO and create deterministic splits."""
    processed: list[dict[str, Any]] = []
    weights: dict[int, float] = {}
    for row in raw_rows:
        tokens = [str(tok) for tok in row["tokens"]]
        raw_tags = row["ner_tags"]
        if len(tokens) != len(raw_tags):
            continue
        labels = repair_bio_tags([NER_ID_TO_BIO[int(t)] for t in raw_tags])
        idx = len(processed)
        processed.append(
            {
                "tokens": tokens,
                "labels": labels,
                "text": " ".join(tokens),
            }
        )
        weights[idx] = 5.0 if len(set(labels)) > 1 else 1.0

    rng = random.Random(SPLIT_SEED)
    all_indices = list(range(len(processed)))
    val_idx = _weighted_sample_indices(all_indices, weights, val_size, rng)
    val_set = set(val_idx)

    rem_after_val = [i for i in all_indices if i not in val_set]
    test_idx = _weighted_sample_indices(rem_after_val, weights, test_size, rng)
    test_set = set(test_idx)

    rem_after_test = [i for i in rem_after_val if i not in test_set]
    train_idx = _weighted_sample_indices(rem_after_test, weights, train_size, rng)

    return {
        "train": datasets.Dataset.from_list([processed[i] for i in train_idx]),
        "validation": datasets.Dataset.from_list([processed[i] for i in val_idx]),
        "test": datasets.Dataset.from_list([processed[i] for i in test_idx]),
    }


def load_fone(**kwargs: Any) -> dict[str, datasets.Dataset]:
    """Load ``vesteinn/sosialurin-faroese-ner`` from its Parquet revision and split."""
    repo_id = str(kwargs.get("dataset_path") or REPO_ID)
    revision = str(kwargs.get("revision") or PARQUET_REVISION)
    raw = datasets.load_dataset(repo_id, revision=revision, split="train")
    return build_fone_splits(list(raw))


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format a FoNE sentence with the clean Faroese instruction prompt."""
    return _PROMPT_TEMPLATE.format(text=doc["text"])


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _find_contiguous_span(
    sample_tokens: Sequence[str],
    entity_words: Sequence[str],
    occupied: Sequence[bool],
    search_start: int,
    matcher: Callable[[str, str], bool],
) -> int | None:
    span_len = len(entity_words)
    num_tokens = len(sample_tokens)
    if span_len == 0 or span_len > num_tokens:
        return None
    max_start = num_tokens - span_len + 1
    candidate_starts = list(range(min(search_start, max_start), max_start)) + list(
        range(0, min(search_start, max_start))
    )
    for start in candidate_starts:
        if any(occupied[start : start + span_len]):
            continue
        if all(
            matcher(tok, word)
            for tok, word in zip(
                sample_tokens[start : start + span_len], entity_words, strict=True
            )
        ):
            return start
    return None


def _match_entity_span(
    sample_tokens: Sequence[str],
    entity_words: Sequence[str],
    occupied: Sequence[bool],
    search_start: int,
) -> int | None:
    def _strip_punct_equal(token: str, word: str) -> bool:
        s_tok = token.strip(string.punctuation).lower()
        s_word = word.strip(string.punctuation).lower()
        return bool(s_word) and s_tok == s_word

    for matcher in (
        lambda tok, word: tok == word,
        lambda tok, word: tok.lower() == word.lower(),
        _strip_punct_equal,
    ):
        start = _find_contiguous_span(
            sample_tokens=sample_tokens,
            entity_words=entity_words,
            occupied=occupied,
            search_start=search_start,
            matcher=matcher,
        )
        if start is not None:
            return start
    return None


def align_json_to_bio(tokens: Sequence[str], raw_output: str) -> tuple[list[str], bool]:
    """Align a predicted JSON entity dict to contiguous BIO token spans."""
    predicted = ["O"] * len(tokens)
    parsed = _extract_json_dict(raw_output)
    if parsed is None:
        return predicted, False

    occupied = [False] * len(tokens)
    for raw_key, entities in parsed.items():
        if not isinstance(raw_key, str) or not isinstance(entities, list):
            continue
        tag = FO_KEY_TO_TAG.get(raw_key.strip().lower())
        if tag is None:
            continue
        search_start = 0
        for entity in entities:
            entity_words = str(entity).split()
            if not entity_words:
                continue
            span_start = _match_entity_span(tokens, entity_words, occupied, search_start)
            if span_start is None:
                continue
            span_end = span_start + len(entity_words)
            predicted[span_start] = f"B-{tag}"
            for offset in range(1, len(entity_words)):
                predicted[span_start + offset] = f"I-{tag}"
            for pos in range(span_start, span_end):
                occupied[pos] = True
            search_start = span_end
    return predicted, True


def bio_to_spans(
    labels: Sequence[str], *, exclude_misc: bool = False
) -> set[tuple[str, int, int]]:
    """Extract CoNLL-style ``(entity_type, start, end_exclusive)`` spans from BIO tags."""
    spans: set[tuple[str, int, int]] = set()
    cur_type: str | None = None
    cur_start: int | None = None

    def _flush(end_idx: int) -> None:
        nonlocal cur_type, cur_start
        if cur_type is not None and cur_start is not None:
            if not (exclude_misc and cur_type == "MISC"):
                spans.add((cur_type, cur_start, end_idx))
        cur_type = None
        cur_start = None

    for idx, tag in enumerate(labels):
        if tag.startswith("B-"):
            _flush(idx)
            cur_type = tag[2:]
            cur_start = idx
        elif tag.startswith("I-"):
            entity_type = tag[2:]
            if cur_type != entity_type:
                _flush(idx)
                cur_type = entity_type
                cur_start = idx
        else:
            _flush(idx)
    _flush(len(labels))
    return spans


def _micro_f1_from_counts(items: Sequence[tuple[int, int, int]]) -> float:
    tp = sum(x[0] for x in items)
    fp = sum(x[1] for x in items)
    fn = sum(x[2] for x in items)
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def micro_f1_agg(items: Sequence[tuple[int, int, int]]) -> float:
    """Aggregate corpus-level span-exact micro-F1."""
    return _micro_f1_from_counts(items)


def process_results(doc: dict[str, Any], results: Sequence[str]) -> dict[str, Any]:
    """Compute span-exact micro-F1 (with and without MISC) and JSON validity."""
    raw = str(results[0]) if results else ""
    pred_bio, json_valid = align_json_to_bio(doc["tokens"], raw)
    gold_bio = list(doc["labels"])

    gold_all = bio_to_spans(gold_bio, exclude_misc=False)
    pred_all = bio_to_spans(pred_bio, exclude_misc=False)
    tp_all = len(gold_all & pred_all)
    fp_all = len(pred_all - gold_all)
    fn_all = len(gold_all - pred_all)

    gold_nm = bio_to_spans(gold_bio, exclude_misc=True)
    pred_nm = bio_to_spans(pred_bio, exclude_misc=True)
    tp_nm = len(gold_nm & pred_nm)
    fp_nm = len(pred_nm - gold_nm)
    fn_nm = len(gold_nm - pred_nm)

    return {
        "micro_f1_no_misc": (tp_nm, fp_nm, fn_nm),
        "micro_f1": (tp_all, fp_all, fn_all),
        "json_valid_rate": 1.0 if json_valid else 0.0,
    }
