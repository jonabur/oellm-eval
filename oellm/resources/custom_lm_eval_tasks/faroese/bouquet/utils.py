"""Document processors for Faroese BOUQuET sentence and paragraph translation."""

from __future__ import annotations

import datasets


def process_sentence_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Normalize BOUQuET ``fao_Latn`` sentence rows into explicit EN/FO columns.

    In ``facebook/bouquet`` config ``fao_Latn``, ``src_text`` holds Faroese
    (``src_lang == 'fao_Latn'``) and ``tgt_text`` holds English
    (``tgt_lang == 'eng_Latn'``).
    """
    return datasets.Dataset.from_dict(
        {
            "uniq_id": list(dataset["uniq_id"]),
            "par_id": list(dataset["par_id"]),
            "fo_text": [str(t).strip() for t in dataset["src_text"]],
            "en_text": [str(t).strip() for t in dataset["tgt_text"]],
        }
    )


def _join_paragraph(rows: list[dict[str, object]], col: str) -> str:
    parts: list[str] = []
    for idx, row in enumerate(rows):
        parts.append(str(row[col]).strip())
        if idx + 1 < len(rows):
            parts.append("\n" if row.get("newline_next") else " ")
    return "".join(parts)


def process_paragraph_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Group BOUQuET ``fao_Latn`` sentences into paragraph pairs by ``par_id``.

    Preserves the first-seen paragraph order and within-paragraph sentence
    order, joining consecutive sentences with ``newline_next``.
    """
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in dataset:
        grouped.setdefault(str(row["par_id"]), []).append(dict(row))

    par_ids = list(grouped.keys())
    return datasets.Dataset.from_dict(
        {
            "par_id": par_ids,
            "fo_text": [_join_paragraph(grouped[pid], "src_text") for pid in par_ids],
            "en_text": [_join_paragraph(grouped[pid], "tgt_text") for pid in par_ids],
        }
    )
