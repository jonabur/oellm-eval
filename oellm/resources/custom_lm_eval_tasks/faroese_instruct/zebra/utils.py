"""Prompt formatting and strict JSON scoring for Faroese Zebra logic puzzles."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

_PROMPT_TEMPLATE = (
    "Her er ein gáta:\n"
    "<riddle>\n{riddle}\n</riddle>\n\n"
    "Hvør hevur hvørjar eginleikar og býr í hvørjum húsum?\n\n"
    "Vinarliga gev títt svar sum JSON dictionary. Hvør key skal vera object_X har X"
    " er húsanummarið. Hvør value skal vera ein listi við eginleikum úr áðurnevndu "
    "flokkunum, sum tilhoyra persóninum í húsi nr. X."
)


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format a Multi-Zebra-Logic Faroese record into an instruction prompt."""
    clues = doc.get("clues") or []
    riddle = f"{doc['introduction']}" + "\n".join(str(c) for c in clues)
    return _PROMPT_TEMPLATE.format(riddle=riddle)


def doc_to_target(doc: dict[str, Any]) -> str:
    """Serialize the gold solution dict to JSON."""
    solution = {k: list(v) for k, v in doc["solution"].items()}
    return json.dumps(solution, ensure_ascii=False)


def extract_json_dict(raw: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from raw model output (handles fences)."""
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
    last_dict: dict[str, Any] | None = None
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            last_dict = obj
    return last_dict


def _is_valid_assignment(obj: Any) -> bool:
    return isinstance(obj, dict) and all(
        isinstance(k, str) and isinstance(v, list) for k, v in obj.items()
    )


def score_zebra(
    prediction_raw: str, solution: dict[str, Sequence[Any]]
) -> dict[str, float]:
    """Score a Zebra puzzle prediction with exact house-key and overcompleteness checks.

    - Mismatched or missing ``object_X`` house keys score 0.0 on both metrics.
    - Nested/unhashable attribute entries are coerced via ``str(x).strip().casefold()``.
    - Overcomplete attribute lists are penalized by subtracting excess items so
      listing every attribute in every house cannot inflate ``cell_acc``.
    """
    parsed = extract_json_dict(prediction_raw)
    if parsed is None or not _is_valid_assignment(parsed):
        return {"puzzle_acc": 0.0, "cell_acc": 0.0}

    label_sets = {
        str(k): {str(attr).strip().casefold() for attr in v} for k, v in solution.items()
    }
    pred_sets = {
        str(k): {str(attr).strip().casefold() for attr in v} for k, v in parsed.items()
    }

    if set(pred_sets.keys()) != set(label_sets.keys()) or not label_sets:
        return {"puzzle_acc": 0.0, "cell_acc": 0.0}

    n_keys = len(label_sets)
    n_elements_per_key = len(next(iter(label_sets.values())))
    total_cells = n_keys * n_elements_per_key
    if total_cells == 0:
        return {"puzzle_acc": 0.0, "cell_acc": 0.0}

    n_correct = 0
    all_exact = True
    for key, gold_attrs in label_sets.items():
        pred_attrs = pred_sets[key]
        if pred_attrs != gold_attrs:
            all_exact = False
        n_matches = len(pred_attrs.intersection(gold_attrs))
        n_excess = max(0, len(pred_attrs) - len(gold_attrs))
        n_correct += max(0, n_matches - n_excess)

    return {
        "puzzle_acc": 1.0 if all_exact else 0.0,
        "cell_acc": float(n_correct) / float(total_cells),
    }


def process_results(doc: dict[str, Any], results: Sequence[str]) -> dict[str, float]:
    """Compute puzzle-level and cell-level accuracy for a Zebra puzzle."""
    raw = str(results[0]) if results else ""
    return score_zebra(raw, doc["solution"])
