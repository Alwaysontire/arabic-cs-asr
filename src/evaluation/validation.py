"""Метрики на сохранённых предсказаниях val и benchmark."""

from collections import defaultdict

import pandas as pd

from src.common.hashing import stable_dict_hash
from src.config.schemas import TextConfig
from src.evaluation import metrics
from src.text.normalize import normalize_text


def reference_hash(predictions: pd.DataFrame) -> str:
    fields = ["utt_id", "source", "reference", "langs"]
    return stable_dict_hash(predictions[fields].sort_values("utt_id").to_dict("records"))


def score_predictions(predictions: pd.DataFrame, text: TextConfig) -> dict:
    counts = defaultdict(list)
    for row in predictions.itertuples(index=False):
        hyp = normalize_text(row.decoded, text.normalize)
        counts[row.source].append(
            metrics.score_pair(
                row.reference,
                hyp,
                langid=text.langid,
                ref_langs=row.langs.split(),
            )
        )

    def summarize(group):
        result = metrics.corpus_metrics(group)
        result["markup_f1"] = None  # Бейзлайн не предсказывает явные теги CS.
        return result

    return {
        "overall": summarize(c for group in counts.values() for c in group),
        "by_source": {name: summarize(group) for name, group in counts.items()},
    }
