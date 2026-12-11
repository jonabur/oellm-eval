"""Faroese MultiIFEval (alexandrainst/multi-ifeval, subset 'fo') verifier.

Reuses lm-eval's canonical IFEval 4-metric scorer (including RegexpTokenizer
word counting rather than punctuation-counting nltk.word_tokenize) and adds
the three multilingual constraint IDs present in ``alexandrainst/multi-ifeval``:
  - ``change_case:capital``
  - ``change_case:lowercase``
  - ``detectable_format:constrained_response_with_argument``
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lm_eval.tasks.ifeval import instructions, instructions_registry
from lm_eval.tasks.ifeval import utils as ifeval_utils


class _MultilingualCapitalLetters(instructions.Instruction):
    """Language-agnostic all-uppercase constraint (no English langdetect)."""

    def build_description(self, **kwargs: Any) -> str:
        self._description_pattern = "Your entire response should be in capital letters."
        return self._description_pattern

    def get_instruction_args(self) -> None:
        return None

    def get_instruction_args_keys(self) -> list[str]:
        return []

    def check_following(self, value: str) -> bool:
        return value.isupper()


class _MultilingualLowercaseLetters(instructions.Instruction):
    """Language-agnostic all-lowercase constraint (no English langdetect)."""

    def build_description(self, **kwargs: Any) -> str:
        self._description_pattern = "Your entire response should be in lowercase."
        return self._description_pattern

    def get_instruction_args(self) -> None:
        return None

    def get_instruction_args_keys(self) -> list[str]:
        return []

    def check_following(self, value: str) -> bool:
        return value.islower()


class _ConstrainedResponseWithArgument(instructions.Instruction):
    """Check whether response contains one of the localized target options."""

    def build_description(
        self, *, options: Sequence[str] | None = None, **kwargs: Any
    ) -> str:
        self._options = [str(opt) for opt in (options or [])]
        self._description_pattern = f"Respond with one of: {self._options}"
        return self._description_pattern

    def get_instruction_args(self) -> dict[str, Any]:
        return {"options": self._options}

    def get_instruction_args_keys(self) -> list[str]:
        return ["options"]

    def check_following(self, value: str) -> bool:
        stripped = value.strip()
        return any(opt in stripped for opt in self._options)


MULTI_IFEVAL_INSTRUCTIONS: dict[str, type[instructions.Instruction]] = {
    **instructions_registry.INSTRUCTION_DICT,
    "change_case:capital": _MultilingualCapitalLetters,
    "change_case:lowercase": _MultilingualLowercaseLetters,
    "detectable_format:constrained_response_with_argument": _ConstrainedResponseWithArgument,
}


def _check_single_response(
    inp: ifeval_utils.InputExample, response: str, *, loose: bool
) -> list[bool]:
    if loose:
        lines = response.split("\n")
        r_first = "\n".join(lines[1:]).strip()
        r_last = "\n".join(lines[:-1]).strip()
        r_both = "\n".join(lines[1:-1]).strip()
        candidates = [
            response,
            response.replace("*", ""),
            r_first,
            r_last,
            r_both,
            r_first.replace("*", ""),
            r_last.replace("*", ""),
            r_both.replace("*", ""),
        ]
    else:
        candidates = [response]

    is_following_list: list[bool] = []
    for idx, instruction_id in enumerate(inp.instruction_id_list):
        instruction_cls = MULTI_IFEVAL_INSTRUCTIONS[instruction_id]
        instruction = instruction_cls(instruction_id)
        kwargs = {k: v for k, v in inp.kwargs[idx].items() if v is not None}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)
        is_following_list.append(
            any(
                bool(cand.strip()) and instruction.check_following(cand)
                for cand in candidates
            )
        )
    return is_following_list


def process_results(doc: dict[str, Any], results: Sequence[str]) -> dict[str, Any]:
    """Compute all 4 canonical IFEval metrics for a Faroese MultiIFEval item."""
    inp = ifeval_utils.InputExample(
        key=doc["key"],
        instruction_id_list=doc["instruction_id_list"],
        prompt=doc["prompt"],
        kwargs=doc["kwargs"],
    )
    response = str(results[0]) if results else ""
    strict_list = _check_single_response(inp, response, loose=False)
    loose_list = _check_single_response(inp, response, loose=True)
    return {
        "prompt_level_strict_acc": float(all(strict_list)),
        "inst_level_strict_acc": strict_list,
        "prompt_level_loose_acc": float(all(loose_list)),
        "inst_level_loose_acc": loose_list,
    }


def agg_inst_level_acc(items: Sequence[Sequence[bool]]) -> float:
    """Aggregate instruction-level binary flags across all prompts."""
    flat = [flag for sublist in items for flag in sublist]
    return sum(flat) / len(flat) if flat else 0.0
