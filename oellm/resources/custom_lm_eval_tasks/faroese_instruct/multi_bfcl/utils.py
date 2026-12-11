"""Dataset loader and official-BFCL-aligned AST scorer for Faroese MultiBFCL."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import datasets

REPO_ID = "syvai/multi-bfcl"
SUBSET = "fo"
MAX_TEST_SAMPLES = 2048
MAX_VAL_SAMPLES = 256
SPLIT_SEED = 42

_RESPONSE_SCHEMA = (
    '{"defs": {"ToolCall": {"properties": {"function": {"title": "Function", '
    '"type": "string"}, "arguments": {"additionalProperties": true, '
    '"title": "Arguments", "type": "object"}}, "required": ["function", '
    '"arguments"], "title": "ToolCall", "type": "object"}}, '
    '"properties": {"tool_calls": {"items": {"ref": "#/defs/ToolCall"}, '
    '"title": "Tool Calls", "type": "array"}}, "required": ["tool_calls"], '
    '"title": "ToolCallingResponse", "type": "object"}'
)

_PROMPT_TEMPLATE = (
    "A list of names and descriptions of functions available, "
    "and a user question is given below: \n"
    "{text}\n"
    "Answer with a JSON, strictly following this (model) schema: "
    f"{_RESPONSE_SCHEMA}. "
    "The value of tool_calls must list the function call(s) to execute "
    "to fulfill the users request, in the right order and number, "
    "using double quotes for all keys and strings, and nothing else "
    "(no additional explanatory text)."
)


def convert_bfcl_row(row: dict[str, Any]) -> dict[str, str]:
    """Convert a ``syvai/multi-bfcl`` source record into prompt/schema/reference fields."""
    messages = json.loads(row["question"])[0]
    if len(messages) == 1 and messages[0]["role"] == "user":
        question = f"Question: {messages[0]['content']}"
    else:
        role_labels = {"system": "System", "user": "Question", "assistant": "Assistant"}
        question = "\n".join(
            f"{role_labels.get(msg['role'], msg['role'].title())}: {msg['content']}"
            for msg in messages
        )
    functions = json.loads(row["function"])
    ground_truth = json.loads(row["ground_truth"])
    function_str = json.dumps(functions, ensure_ascii=False)
    return {
        "text": f"Functions:\n{function_str}\n{question}",
        "function": function_str,
        "target_text": json.dumps(ground_truth, ensure_ascii=False),
    }


def load_multi_bfcl(**kwargs: Any) -> dict[str, datasets.Dataset]:
    """Load ``syvai/multi-bfcl`` (``fo``) and split into disjoint test and validation."""
    repo_id = str(kwargs.get("dataset_path") or REPO_ID)
    subset = str(kwargs.get("dataset_name") or SUBSET)
    source = datasets.load_dataset(repo_id, name=subset, split="test")
    required = MAX_TEST_SAMPLES + MAX_VAL_SAMPLES
    if len(source) < required:
        raise ValueError(
            f"MultiBFCL {subset} requires {required} rows; found {len(source)}."
        )
    shuffled = source.shuffle(seed=SPLIT_SEED)
    test = shuffled.select(range(MAX_TEST_SAMPLES)).map(
        convert_bfcl_row, remove_columns=source.column_names
    )
    val = shuffled.select(range(MAX_TEST_SAMPLES, required)).map(
        convert_bfcl_row, remove_columns=source.column_names
    )
    return {"validation": val, "test": test}


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format a converted MultiBFCL record into its instruction prompt."""
    return _PROMPT_TEMPLATE.format(text=doc["text"])


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return cleaned


def evaluate_toolcall_response(
    pred_calls_str: str,
    ref_calls_str: str,
    descriptions: list[dict[str, Any]],
) -> tuple[bool, bool]:
    """Validate predicted tool calls against BFCL AST semantics.

    Returns ``(is_correct, json_valid)``. Rejects invented arguments, validates
    supplied optional arguments, matches function schemas by name, and uses
    case-insensitive trimmed string comparison per official BFCL.
    """
    cleaned = _strip_code_fences(pred_calls_str)
    try:
        pred_calls_dict = json.loads(cleaned)
        if not isinstance(pred_calls_dict, dict) or "tool_calls" not in pred_calls_dict:
            return False, False
        pred_calls = pred_calls_dict["tool_calls"]
        if not isinstance(pred_calls, list):
            return False, False
    except json.JSONDecodeError:
        return False, False

    ref_calls = json.loads(ref_calls_str)
    if len(pred_calls) != len(ref_calls):
        return False, True

    for pred_call, ref_call in zip(pred_calls, ref_calls, strict=True):
        if not isinstance(pred_call, dict):
            return False, True
        if "function" not in pred_call or "arguments" not in pred_call:
            return False, True
        pred_name = pred_call["function"]
        pred_args = pred_call["arguments"]
        if not isinstance(pred_name, str) or not isinstance(pred_args, dict):
            return False, True

        ref_name, ref_args = next(iter(ref_call.items()))
        if pred_name != ref_name:
            return False, True

        description = next(
            (fn for fn in descriptions if fn.get("name") == ref_name), None
        )
        if description is None:
            return False, True

        parameters = description.get("parameters")
        required_args = (
            parameters.get("required") if isinstance(parameters, dict) else None
        )

        # Reject invented / unexpected arguments not present in the reference schema.
        for key in pred_args:
            if key not in ref_args:
                return False, True

        for key, values in ref_args.items():
            is_required = key in (required_args or [])
            if key not in pred_args:
                if "" in values and not is_required:
                    continue
                if not is_required and required_args:
                    continue
                return False, True

            pred_val = pred_args[key]
            if isinstance(pred_val, str):
                norm_pred = pred_val.strip().casefold()
                norm_vals = [
                    v.strip().casefold() if isinstance(v, str) else v for v in values
                ]
                if norm_pred not in norm_vals:
                    return False, True
            elif pred_val not in values:
                return False, True

    return True, True


def process_results(doc: dict[str, Any], results: Sequence[str]) -> dict[str, float]:
    """Score a MultiBFCL prediction against its per-row schema and reference."""
    raw = str(results[0]) if results else ""
    descriptions = json.loads(doc["function"])
    is_correct, json_valid = evaluate_toolcall_response(
        raw, doc["target_text"], descriptions
    )
    return {
        "tool_calling_acc": 1.0 if is_correct else 0.0,
        "json_valid_rate": 1.0 if json_valid else 0.0,
    }
