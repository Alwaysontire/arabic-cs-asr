"""Нода отчёта по синтезу"""


from __future__ import annotations

import pandas as pd

from src.reporting import build_synth_report


def synth_report_node(synth_scored: pd.DataFrame, synth_stats: dict, reporting: dict) -> str:
    """
    Args:
        synth_scored (pd.DataFrame): Все синтезированные строки с оценками судьи.
        synth_stats (dict): Сводка отбраковки.
        reporting (dict): ``params:reporting``; ключи ``synth_name``, ``n_examples``, ``plotly``.

    Returns:
        str: HTML-отчёт.
    """
    return build_synth_report(
        synth_scored,
        synth_stats,
        synth_name=reporting["synth_name"],
        n_examples=reporting.get("n_examples", 30),
        plotly=reporting.get("plotly", "cdn"),
    )
