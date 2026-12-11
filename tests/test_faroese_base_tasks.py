"""Tests for Faroese base, translation, and BPB lm-eval tasks and task groups."""

from __future__ import annotations

import importlib.util
from importlib.resources import files

import datasets
import pytest

from oellm.task_groups import (
    _collect_dataset_specs,
    _expand_task_groups,
    _resolve_task_languages,
    _select_tasks,
    primary_metric_map,
)

CUSTOM_ROOT = files("oellm.resources") / "custom_lm_eval_tasks"
FAROESE_DIR = CUSTOM_ROOT / "faroese"


def _load_utils(subpath: str):
    path = FAROESE_DIR / subpath / "utils.py"
    spec = importlib.util.spec_from_file_location(f"faroese_{subpath}_utils", str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_faroese_super_group_expands_all_base_tasks():
    jobs = _expand_task_groups(["faroese"])
    tasks = {(j.task, j.n_shot, j.suite) for j in jobs}
    assert tasks == {
        ("multiblimp_fao", 0, "lm-eval-harness"),
        ("global_piqa_nonparallel_cloze_fao_latn", 0, "lm-eval-harness"),
        ("global_piqa_parallel_cloze_fao_latn", 0, "lm-eval-harness"),
        ("sib200_fao_Latn_7shot_mcf", 7, "lm-eval-harness"),
        ("gsm_symbolic_fao_orig_cot", 8, "lm-eval-harness"),
        ("gsm_symbolic_fao_synth_cot", 8, "lm-eval-harness"),
        ("foqa_fo", 4, "lm-eval-harness"),
        ("fosent_fo", 5, "lm-eval-harness"),
        ("flores200_eng_Latn_fao_Latn", 5, "lm-eval-harness"),
        ("flores200_fao_Latn_eng_Latn", 5, "lm-eval-harness"),
        ("bouquet_en_fo_sentence", 5, "lm-eval-harness"),
        ("bouquet_en_fo_paragraph", 5, "lm-eval-harness"),
        ("bouquet_fo_en_sentence", 5, "lm-eval-harness"),
        ("bouquet_fo_en_paragraph", 5, "lm-eval-harness"),
        ("flores_bpb_fao_Latn", 0, "lm-eval-harness"),
    }


def test_every_faroese_task_resolves_to_fao_latn_and_all_bracket():
    for _suite, task in _select_tasks(["faroese"]):
        assert task.languages == ["fao_Latn"], f"{task.name} resolved to {task.languages}"
    all_fao = {j.task for j in _expand_task_groups(["all[fao_Latn]"])}
    faroese_tasks = {j.task for j in _expand_task_groups(["faroese"])}
    assert faroese_tasks <= all_fao
    assert _resolve_task_languages(
        "flores200_eng_Latn_fao_Latn", "eng_Latn-fao_Latn"
    ) == ["fao_Latn"]
    assert _resolve_task_languages(
        "flores200_fao_Latn_eng_Latn", "fao_Latn-eng_Latn"
    ) == ["fao_Latn"]


def test_faroese_primary_metrics_and_dataset_specs():
    metrics = primary_metric_map()
    assert metrics["multiblimp_fao"] == "acc"
    assert metrics["global_piqa_nonparallel_cloze_fao_latn"] == "acc_bytes"
    assert metrics["global_piqa_parallel_cloze_fao_latn"] == "acc_bytes"
    assert metrics["sib200_fao_Latn_7shot_mcf"] == "acc"
    assert metrics["gsm_symbolic_fao_orig_cot"] == "exact_match"
    assert metrics["gsm_symbolic_fao_synth_cot"] == "exact_match"
    assert metrics["foqa_fo"] == "f1"
    assert metrics["fosent_fo"] == "mcc"
    assert metrics["flores200_eng_Latn_fao_Latn"] == "chrf++"
    assert metrics["bouquet_en_fo_sentence"] == "chrf++"
    assert metrics["flores_bpb_fao_Latn"] == "bits_per_byte"

    repos = {spec.repo_id for spec in _collect_dataset_specs(["faroese"])}
    assert repos == {
        "jumelet/multiblimp",
        "mrlbenchmarks/global-piqa-nonparallel",
        "mrlbenchmarks/global-piqa-parallel",
        "Davlan/sib200",
        "danish-foundation-models/multilingual-gsm-symbolic",
        "alexandrainst/foqa",
        "hafsteinn/faroese_sentiment_analysis",
        "facebook/flores",
        "facebook/bouquet",
    }


def test_lm_eval_task_manager_discovers_all_faroese_tasks():
    from lm_eval.tasks import TaskManager

    tm = TaskManager(include_path=str(CUSTOM_ROOT))
    expected = {j.task for j in _expand_task_groups(["faroese"])}
    missing = expected - set(tm.all_tasks)
    assert not missing, f"Tasks not discovered by lm_eval: {sorted(missing)}"


def test_sib200_sampler_and_metrics():
    utils = _load_utils("sib200")
    docs = [
        {"text": f"doc-{cat}-{i}", "category": cat}
        for cat in utils.CATEGORIES
        for i in range(3)
    ]

    sampler = utils.BalancedSIB200Sampler(df=docs, rnd=42)
    assert sampler.sample(0) == []
    sampled = sampler.sample(7, eval_doc=docs[0])
    assert len(sampled) == 7
    assert {d["category"] for d in sampled} == set(utils.CATEGORIES)
    assert docs[0] not in sampled

    with pytest.raises(ValueError, match="multiple of 7"):
        sampler.sample(5)

    res_ok = utils.process_results(
        {"category": "travel"}, [(-5.0, False), (-0.1, False)] + [(-4.0, False)] * 5
    )
    assert res_ok["acc"] == 1.0
    assert res_ok["macro_f1"] == (1, 1)
    assert utils.macro_f1_agg([(i, i) for i in range(7)]) == pytest.approx(1.0)
    assert utils.weighted_f1_agg([(0, 0), (1, 1)]) == pytest.approx(1.0)


def test_foqa_scoring_preserves_faroese_diacritics_and_articles():
    utils = _load_utils("foqa")
    # Faroese diacritics must be preserved and 'a' must NOT be stripped as an English article
    assert utils.normalize_answer("Á Tórshavn, a!") == "á tórshavn a"
    assert utils.exact_match_score("Føroyingahavnini.", "føroyingahavnini") == 1.0
    assert utils.f1_score(
        "Alfredo Binda og Eddy Merckx", "Alfredo Binda, Fausto Coppi og Eddy Merckx"
    ) == pytest.approx(2 * (5 / 5) * (5 / 7) / ((5 / 5) + (5 / 7)))
    out = utils.process_results(
        {"answers": {"text": ["Føroyar", "Tórshavn"]}},
        ["Tórshavn!"],
    )
    assert out == {"f1": 1.0, "exact_match": 1.0}


def test_fosent_label_merging_splits_and_scoring():
    utils = _load_utils("fosent")
    assert utils.merge_labels(1, 1) == "positive"
    assert utils.merge_labels(0, 1) == "positive"
    assert utils.merge_labels(-1, 0) == "negative"
    assert utils.merge_labels(-1, 1) is None
    assert utils.merge_labels(None, 0) == "neutral"
    assert utils.merge_labels(float("nan"), float("nan")) is None

    # Synthetic 60-article dataset: verify determinism and zero cross-split leakage
    raw_rows = [
        {
            "News article": f"Grein nummar {i} um Føroyar og veðrið í dag.",
            "Selected Sentence": f"Setningur nummar {i} er stuttur.",
            "News label - Annotator 1": (i % 3) - 1,
            "News label - Annotator 2": (i % 3) - 1,
            "Sentence label - Annotator 1": ((i + 1) % 3) - 1,
            "Sentence label - Annotator 2": ((i + 1) % 3) - 1,
        }
        for i in range(60)
    ]
    splits_a = utils.build_fosent_splits(raw_rows)
    splits_b = utils.build_fosent_splits(raw_rows)
    for name in ("train", "validation", "test"):
        assert list(splits_a[name]["text"]) == list(splits_b[name]["text"])
        assert len(splits_a[name]) > 0

    train_texts = set(splits_a["train"]["text"])
    val_texts = set(splits_a["validation"]["text"])
    test_texts = set(splits_a["test"]["text"])
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)

    # Article/sentence pair must never straddle splits
    for i in range(60):
        art = raw_rows[i]["News article"]
        sent = raw_rows[i]["Selected Sentence"]
        for split_set in (train_texts, val_texts, test_texts):
            assert (art in split_set) == (sent in split_set)

    r = utils.process_results(
        {"label_fo": "negativt"}, [(-2.0, False), (-3.0, False), (-0.5, False)]
    )
    assert r["acc"] == 1.0
    assert utils.mcc_agg([(0, 0), (1, 1), (2, 2)]) == pytest.approx(1.0)
    assert utils.macro_f1_agg([(0, 0), (1, 1), (2, 2)]) == pytest.approx(1.0)


def test_bouquet_sentence_and_paragraph_processors():
    utils = _load_utils("bouquet")
    raw = datasets.Dataset.from_dict(
        {
            "uniq_id": ["u1", "u2", "u3"],
            "par_id": ["P1", "P1", "P2"],
            "src_text": ["Fyrsti setningur. ", "Annar setningur.", "Triði setningur."],
            "tgt_text": ["First sentence. ", "Second sentence.", "Third sentence."],
            "newline_next": [True, False, False],
        }
    )
    sents = utils.process_sentence_docs(raw)
    assert list(sents["en_text"]) == [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
    ]
    assert list(sents["fo_text"]) == [
        "Fyrsti setningur.",
        "Annar setningur.",
        "Triði setningur.",
    ]

    pars = utils.process_paragraph_docs(raw)
    assert list(pars["par_id"]) == ["P1", "P2"]
    assert list(pars["en_text"]) == [
        "First sentence.\nSecond sentence.",
        "Third sentence.",
    ]
    assert list(pars["fo_text"]) == [
        "Fyrsti setningur.\nAnnar setningur.",
        "Triði setningur.",
    ]


def test_flores_bpb_faroese_processor():
    utils = _load_utils("flores_bpb")
    ds = datasets.Dataset.from_dict(
        {"URL": ["u1", "u1", "u2"], "sentence": ["Eitt.", "Tvey. ", "Trý."]}
    )
    out = utils.process_docs(ds)
    assert list(out["URL"]) == ["u1", "u2"]
    assert list(out["text"]) == ["Eitt. Tvey.", "Trý."]
