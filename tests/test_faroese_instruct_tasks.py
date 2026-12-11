"""Tests for Faroese instruct/SFT lm-eval tasks and audited scorer regressions."""

from __future__ import annotations

import importlib.util
import json
from importlib.resources import files

import pytest

from oellm.task_groups import (
    DatasetSpec,
    _collect_dataset_specs,
    _expand_task_groups,
    _select_tasks,
    primary_metric_map,
)

CUSTOM_ROOT = files("oellm.resources") / "custom_lm_eval_tasks"
INSTRUCT_DIR = CUSTOM_ROOT / "faroese_instruct"


def _load_utils(subpath: str):
    path = INSTRUCT_DIR / subpath / "utils.py"
    spec = importlib.util.spec_from_file_location(
        f"faroese_instruct_{subpath}_utils", str(path)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_faroese_instruct_group_expands_and_resolves_to_fao_latn():
    jobs = _expand_task_groups(["faroese-instruct"])
    assert {(j.task, j.n_shot, j.suite) for j in jobs} == {
        ("multi_ifeval_fo", 0, "lm-eval-harness"),
        ("zebra_puzzles_easy_fo", 0, "lm-eval-harness"),
        ("zebra_puzzles_hard_fo", 0, "lm-eval-harness"),
        ("fone_fo", 0, "lm-eval-harness"),
        ("multi_bfcl_fo", 0, "lm-eval-harness"),
    }
    for _suite, task in _select_tasks(["faroese-instruct"]):
        assert task.languages == ["fao_Latn"], f"{task.name} -> {task.languages}"

    all_fao = {j.task for j in _expand_task_groups(["all[fao_Latn]"])}
    assert {j.task for j in jobs} <= all_fao


def test_faroese_instruct_metrics_and_dataset_revision_spec():
    metrics = primary_metric_map()
    assert metrics["multi_ifeval_fo"] == "prompt_level_strict_acc"
    assert metrics["zebra_puzzles_easy_fo"] == "puzzle_acc"
    assert metrics["zebra_puzzles_hard_fo"] == "puzzle_acc"
    assert metrics["fone_fo"] == "micro_f1_no_misc"
    assert metrics["multi_bfcl_fo"] == "tool_calling_acc"

    specs = _collect_dataset_specs(["faroese-instruct"])
    assert (
        DatasetSpec(
            repo_id="vesteinn/sosialurin-faroese-ner",
            subset=None,
            revision="refs/convert/parquet",
        )
        in specs
    )


def test_lm_eval_discovers_all_faroese_instruct_tasks():
    from lm_eval.tasks import TaskManager

    tm = TaskManager(include_path=str(CUSTOM_ROOT))
    expected = {j.task for j in _expand_task_groups(["faroese-instruct"])}
    missing = expected - set(tm.all_tasks)
    assert not missing, f"Tasks not discovered by lm_eval: {sorted(missing)}"


def test_multi_ifeval_multilingual_constraints_and_canonical_word_count():
    utils = _load_utils("multi_ifeval")

    # Capital/lowercase constraints accept Faroese text without English langdetect
    doc_cap = {
        "key": 1,
        "prompt": "Skriva við stórum bókstavum.",
        "instruction_id_list": ["change_case:capital"],
        "kwargs": [{}],
    }
    assert (
        utils.process_results(doc_cap, ["FØROYAR ERU VAKRAR!"])["prompt_level_strict_acc"]
        == 1.0
    )
    assert (
        utils.process_results(doc_cap, ["Føroyar eru vakrar!"])["prompt_level_strict_acc"]
        == 0.0
    )

    # Constrained response with localized options + loose stripping of markdown preamble
    doc_opt = {
        "key": 2,
        "prompt": "Svara ja ella nei.",
        "instruction_id_list": ["detectable_format:constrained_response_with_argument"],
        "kwargs": [{"options": ["Mítt svar er ja.", "Mítt svar er nei."]}],
    }
    assert (
        utils.process_results(doc_opt, ["Mítt svar er ja."])["prompt_level_strict_acc"]
        == 1.0
    )
    res_loose = utils.process_results(doc_opt, ["Mítt svar er *nei*."])
    assert res_loose["prompt_level_strict_acc"] == 0.0
    assert res_loose["prompt_level_loose_acc"] == 1.0

    # Canonical RegexpTokenizer(r"\w+") word count: "one, two." is 2 words, not 4 (I3 fix)
    doc_words = {
        "key": 3,
        "prompt": "Write less than 3 words.",
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"relation": "less than", "num_words": 3}],
    }
    assert (
        utils.process_results(doc_words, ["eitt, tvey."])["prompt_level_strict_acc"]
        == 1.0
    )
    assert utils.agg_inst_level_acc([[True, False], [True]]) == pytest.approx(2 / 3)


def test_zebra_scorer_rejects_swapped_keys_overcomplete_lists_and_nested_values():
    utils = _load_utils("zebra")
    gold = {
        "object_1": ["Frakland", "hekla", "skógarjarðber"],
        "object_2": ["Niðurlond", "tennis", "appilsin"],
    }

    # Exact match inside markdown code fence
    fenced = "```json\n" + json.dumps(gold, ensure_ascii=False) + "\n```"
    assert utils.score_zebra(fenced, gold) == {"puzzle_acc": 1.0, "cell_acc": 1.0}

    # Swapped house keys must score 0 (I2 fix)
    swapped = json.dumps({"object_2": gold["object_1"], "object_1": gold["object_2"]})
    assert utils.score_zebra(swapped, gold) == {"puzzle_acc": 0.0, "cell_acc": 0.0}

    # Wrong key names must score 0 (I2 fix)
    wrong_keys = json.dumps({"house_1": gold["object_1"], "house_2": gold["object_2"]})
    assert utils.score_zebra(wrong_keys, gold) == {"puzzle_acc": 0.0, "cell_acc": 0.0}

    # Listing all 6 attributes in every house must be penalized to 0 (I2 fix)
    all_attrs = gold["object_1"] + gold["object_2"]
    overcomplete = json.dumps({"object_1": all_attrs, "object_2": all_attrs})
    assert utils.score_zebra(overcomplete, gold) == {"puzzle_acc": 0.0, "cell_acc": 0.0}

    # Nested unhashable attribute values must not crash scoring
    nested = json.dumps({"object_1": [["Frakland"], {"a": 1}], "object_2": ["Niðurlond"]})
    res = utils.score_zebra(nested, gold)
    assert res["puzzle_acc"] == 0.0
    assert 0.0 <= res["cell_acc"] <= 1.0


def test_fone_prompt_has_no_icelandic_and_contiguous_span_alignment_fixes_substrings():
    utils = _load_utils("fone")
    prompt = utils.doc_to_text({"text": "Annabelle fór til Tórshavn."})
    # T3 fix: no Icelandic leakage
    assert "Þú ættir að skila" not in prompt
    assert "Finn nevndu eindirnar" in prompt

    # T1 fix: "Ann" must NOT match substring inside "Annabelle"
    tokens = ["Annabelle", "og", "Ann", "fóru", "til", "North", "Bank", "í", "North", "."]
    raw_pred = json.dumps(
        {
            "persónur": ["Ann"],
            "felagsskapur": ["North Bank"],
            "staður": ["North"],
            "ymiskt": [],
        },
        ensure_ascii=False,
    )
    bio, valid = utils.align_json_to_bio(tokens, raw_pred)
    assert valid is True
    assert bio == ["O", "O", "B-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"]

    doc = {
        "tokens": tokens,
        "labels": ["O", "O", "B-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"],
    }
    res = utils.process_results(doc, [raw_pred])
    assert res["json_valid_rate"] == 1.0
    assert utils.micro_f1_agg([res["micro_f1_no_misc"]]) == pytest.approx(1.0)
    assert utils.micro_f1_agg([res["micro_f1"]]) == pytest.approx(1.0)

    # Orphan I- tag repair and deterministic splits
    assert utils.repair_bio_tags(["O", "I-PER", "I-PER", "I-LOC"]) == [
        "O",
        "B-PER",
        "I-PER",
        "B-LOC",
    ]
    raw_rows = [
        {"tokens": ["Orð", str(i)], "ner_tags": [6 if i % 2 == 0 else 16, 16]}
        for i in range(40)
    ]
    s1 = utils.build_fone_splits(raw_rows, train_size=10, val_size=5, test_size=15)
    s2 = utils.build_fone_splits(raw_rows, train_size=10, val_size=5, test_size=15)
    for sp in ("train", "validation", "test"):
        assert list(s1[sp]["text"]) == list(s2[sp]["text"])
    assert set(s1["train"]["text"]).isdisjoint(set(s1["validation"]["text"]))
    assert set(s1["train"]["text"]).isdisjoint(set(s1["test"]["text"]))
    assert set(s1["validation"]["text"]).isdisjoint(set(s1["test"]["text"]))


def test_multi_bfcl_ast_scorer_validates_optional_and_rejects_invented_args():
    utils = _load_utils("multi_bfcl")
    descriptions = [
        {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    ref_calls = json.dumps(
        [{"get_weather": {"city": ["Tórshavn"], "unit": ["celsius", ""]}}]
    )

    # Exact match inside code fences + case-insensitive string comparison
    pred_ok = '```json\n{"tool_calls": [{"function": "get_weather", "arguments": {"city": "tórshavn"}}]}\n```'
    assert utils.evaluate_toolcall_response(pred_ok, ref_calls, descriptions) == (
        True,
        True,
    )

    # Wrong optional argument must be REJECTED (I1 fix)
    pred_bad_opt = json.dumps(
        {
            "tool_calls": [
                {
                    "function": "get_weather",
                    "arguments": {"city": "Tórshavn", "unit": "kelvin"},
                }
            ]
        }
    )
    assert utils.evaluate_toolcall_response(pred_bad_opt, ref_calls, descriptions) == (
        False,
        True,
    )

    # Invented extra argument must be REJECTED (I1 fix)
    pred_invented = json.dumps(
        {
            "tool_calls": [
                {
                    "function": "get_weather",
                    "arguments": {"city": "Tórshavn", "invented": 123},
                }
            ]
        }
    )
    assert utils.evaluate_toolcall_response(pred_invented, ref_calls, descriptions) == (
        False,
        True,
    )

    # Invalid JSON reports (False, False)
    assert utils.evaluate_toolcall_response("not json", ref_calls, descriptions) == (
        False,
        False,
    )
