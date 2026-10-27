"""HTML-отчёт по прогону синтеза: сколько осталось, почему отбраковано, где ставить пороги"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from typing import Literal

import numpy as np
import pandas as pd

from src.reporting._template import _CHART_JS, _TEMPLATE
from src.reporting.section import Cell, Section, fmt_duration, fmt_num, line_chart, stat_tiles, table

PLOTLY_CDN = "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"

_REASONS = {
    "tts_failed": "TTS не вернул аудио",
    "too_long": "длиннее окна судьи",
    "speed": "темп вне диапазона",
    "len_ratio": "число слов не совпало",
    "cer_matrix": "CER арабской части выше порога",
    "cer": "CER выше порога",
    "wer": "WER выше порога",
    "cs_recall": "вставки не распознаны",
}


def _summary(stats: dict) -> Section:
    tiles = [
        ("Принято", fmt_num(stats["n_kept"]), f"из {fmt_num(stats['n_total'])}"),
        ("Доля принятых", f"{stats['kept_share'] * 100:.1f}%", None),
        ("Часов речи", fmt_num(stats["hours_kept"], 1), fmt_duration(stats["hours_kept"] * 3600)),
        ("Голосов", fmt_num(stats["kept_by_speaker"]), None),
    ]
    med = stats["median"]
    rows = [[k, Cell(fmt_num(v, 3), numeric=True)] for k, v in med.items()]
    return Section("Сводка", stat_tiles(tiles) + table(["Медиана по синтезу", "Значение"], rows))


def _rejects(stats: dict) -> Section:
    total = max(stats["n_total"], 1)
    rows = [[_REASONS.get(k, k), Cell(fmt_num(v), numeric=True), Cell(f"{v / total * 100:.1f}%", numeric=True)]
            for k, v in sorted(stats["reject_reasons"].items(), key=lambda kv: -kv[1])]
    body = table(["Причина", "Строк", "Доля"], rows) if rows else '<p class="note">Отбракованных нет</p>'
    return Section("Отбраковка", body, note="Причины проверяются по порядку: первая сработавшая")


def _breakdown(stats: dict) -> Section:
    def block(title: str, d: dict) -> str:
        rows = [[k, Cell(fmt_num(v), numeric=True)] for k, v in sorted(d.items(), key=lambda kv: -kv[1])]
        return f"<figure><figcaption>{escape(title)}</figcaption>{table(['', 'Строк'], rows)}</figure>"
    return Section("Принятые по группам", '<div class="grid-2">'
                   + block("Диалект", stats["kept_by_dialect"]) + block("Язык вставок", stats["kept_by_foreign_lang"])
                   + "</div>")


def _threshold_curves(scored: pd.DataFrame) -> Section | None:
    """Доля строк, прошедших фильтр, в зависимости от порога — помогает выбрать max_cer / min_cs_recall"""
    judged = scored.dropna(subset=["judge_text"])
    if judged.empty:
        return None
    grid = np.linspace(0, 1, 41)

    def curve(col: str, name: str, slot: int, upper: bool = True) -> dict | None:
        v = judged[col].dropna().astype(float).to_numpy()
        if not v.size:
            return None
        y = [float((v <= t).mean() if upper else (v >= t).mean()) for t in grid]
        return {"name": name, "slot": slot, "x": grid.tolist(), "y": y}

    # Разрыв между CER арабской части и полным CER — сколько ошибок судьи приходится на вставки
    series = [s for s in (
        curve("cer_matrix", "CER арабской части ≤ x", 1),
        curve("cer", "CER всего текста ≤ x", 2),
        curve("wer", "WER ≤ x", 3),
        curve("cs_recall", "CS recall ≥ x", 4, upper=False),
    ) if s]
    chart = line_chart(series, x_title="Порог", y_title="Доля прошедших судью", chart_id="chart-thresholds")
    return Section("Выбор порогов", f"<figure>{chart}</figure>",
                   note="По строкам, дошедшим до судьи; пороги задаются в synthesis.roundtrip")


def _examples(scored: pd.DataFrame, n: int) -> Section:
    def rows(df: pd.DataFrame) -> list[list[str]]:
        f = lambda v: fmt_num(v, 3) if pd.notna(v) else "—"  # noqa: E731
        return [[str(r.reject or "ok"), f(r.cer_matrix), f(r.cer), f(r.cs_recall), str(r.text), str(r.judge_text or "")]
                for r in df.head(n).itertuples(index=False)]
    judged = scored.dropna(subset=["judge_text"])
    bad = judged[judged["reject"].notna()].sort_values("cer", ascending=False)
    good = judged[judged["reject"].isna()].sample(frac=1.0, random_state=0)
    header = ["Статус", "CER араб.", "CER", "CS recall", "Текст", "Судья"]
    body = (f"<details open><summary>Отбракованные (худший CER)</summary>{table(header, rows(bad))}</details>"
            f"<details><summary>Принятые (случайные)</summary>{table(header, rows(good))}</details>")
    return Section("Примеры", f'<div dir="auto">{body}</div>')


def build_synth_report(
    scored: pd.DataFrame,
    stats: dict,
    *,
    synth_name: str,
    n_examples: int = 30,
    plotly: Literal["cdn", "inline"] = "cdn",
) -> str:
    sections = [s for s in (_summary(stats), _rejects(stats), _breakdown(stats),
                            _threshold_curves(scored), _examples(scored, n_examples)) if s]
    body = "".join(s.render() for s in sections)

    has_charts = 'class="chart"' in body
    if not has_charts:
        plotly_tag = ""
    elif plotly == "inline":
        from plotly.offline import get_plotlyjs
        plotly_tag = f"<script>{get_plotlyjs()}</script>"
    else:
        plotly_tag = f'<script src="{PLOTLY_CDN}"></script>'

    return _TEMPLATE.format(
        title=escape(f"Синтетика: {synth_name}"),
        generated=escape(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
        body=body,
        plotly_tag=plotly_tag,
        chart_js=_CHART_JS if has_charts else "",
    )
