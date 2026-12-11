"""Article-grouped FLORES-200 BPB document processor for Faroese."""

import datasets


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Join sentences sharing a source article URL in original order."""
    articles: dict[str, list[str]] = {}
    for url, sentence in zip(dataset["URL"], dataset["sentence"], strict=True):
        articles.setdefault(url, []).append(sentence.strip())
    return datasets.Dataset.from_dict(
        {
            "URL": list(articles),
            "text": [" ".join(sentences) for sentences in articles.values()],
        }
    )
