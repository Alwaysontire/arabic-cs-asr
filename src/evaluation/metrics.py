"""Метрики ASR с code-switching

Общие: WER, CER. По вставкам (слова эталона на en/fr):
  cer_foreign      — посимвольная ошибка на иноязычных отрезках эталона;
  cs_recall        — доля вставок, распознанных дословно;
  cs_precision     — доля латинских слов гипотезы, совпавших с эталоном;
  pier             — ошибки (S+D) только на вставках / число вставок (point-of-interest error rate);
  script_confusion — доля вставок, записанных арабской графикой (типичный провал Whisper:
                     «كمبيوتر» вместо «computer»);
  switch_f1        — F1 по точкам смены языка (по пословным языкам гипотезы, допуск ±1 слово);
  markup_f1        — то же по явным токенам разметки в гипотезе (если модель их выдаёт).
По матричному языку (арабскому):
  cer_matrix       — CER только по арабским словам: из гипотезы исключены слова, выровненные
                     на вставки (транслитерации «كمبيوتر» за «computer» не штрафуются);
  len_ratio        — слов в гипотезе / слов в эталоне (повторы, обрывы).

Выравнивание своё (Левенштейн по словам), чтобы атрибутировать каждую ошибку
слову эталона и его языку. Всё считается на нормализованном тексте без разметки.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from itertools import groupby

from src.config.schemas import LangIdConfig, MarkupConfig
from src.text.langid import FOREIGN, script_of, switch_points, tag_words
from src.text.markup import markup_switch_positions

SWITCH_TOLERANCE = 1


def align_words(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, int | None, int | None]]:
    """Выравнивание Левенштейна: список ``(op, ref_idx, hyp_idx)``, op ∈ C/S/D/I"""

    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1])
            dp[i][j] = min(sub, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("C" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    return ops[::-1]


def edit_distance(a: str, b: str) -> int:
    """Посимвольное расстояние Левенштейна"""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _match_points(ref_pts: list[int], hyp_pts: list[int], tol: int = SWITCH_TOLERANCE) -> int:
    """Жадное сопоставление точек переключения с допуском; возвращает число совпавших"""
    used: set[int] = set()
    hits = 0
    for r in ref_pts:
        for k, h in enumerate(hyp_pts):
            if k not in used and abs(h - r) <= tol:
                used.add(k)
                hits += 1
                break
    return hits


def foreign_spans(
    ref_w: Sequence[str],
    hyp_w: Sequence[str],
    ref_langs: Sequence[str],
    ops: list[tuple[str, int | None, int | None]],
) -> Iterable[tuple[str, str]]:
    """Пары для CER по непрерывным отрезкам en/fr между арабскими словами эталона.

    Берём гипотезу в любой графике. Как и в matrix_words, относим соседние
    операции I к вставке, включая разбиения одного слова на несколько слов.
    Группа из одних I между арабскими словами сюда не входит.
    """
    def candidate(op):
        ri = op[1]
        return ri is None or ref_langs[ri] in FOREIGN

    for keep, group in groupby(ops, candidate):
        if keep:
            span = list(group)
            ref = [ref_w[ri] for _, ri, _ in span if ri is not None]
            if ref:
                yield " ".join(ref), " ".join(hyp_w[hi] for _, _, hi in span if hi is not None)


def matrix_words(
    ref_w: Sequence[str],
    hyp_w: Sequence[str],
    ref_langs: Sequence[str],
    ops: list[tuple[str, int | None, int | None]],
) -> tuple[str, str]:
    """Арабская часть эталона и гипотезы для ``cer_matrix``

    Из гипотезы выкидываются: латиница; слова, выровненные на вставку эталона;
    вставки (I) рядом с ними — транслитерация может разбить слово на два («لاب توب»).
    """
    def near_foreign(k: int, step: int) -> bool:
        while 0 <= k < len(ops) and ops[k][0] == "I":
            k += step
        return 0 <= k < len(ops) and ref_langs[ops[k][1]] in FOREIGN

    hyp_keep = []
    for k, (op, ri, hi) in enumerate(ops):
        if hi is None or script_of(hyp_w[hi]) != "arabic":
            continue
        if op == "I":
            if near_foreign(k - 1, -1) or near_foreign(k + 1, 1):
                continue
        elif ref_langs[ri] in FOREIGN:
            continue
        hyp_keep.append(hyp_w[hi])
    ref_keep = [w for w, lang in zip(ref_w, ref_langs) if lang == "ar"]
    return " ".join(ref_keep), " ".join(hyp_keep)


@dataclass
class Counts:
    """Счётчики по одной паре (или сумма по корпусу) — из них считаются все метрики"""

    n_utts: int = 0
    n_ref_words: int = 0
    n_hyp_words: int = 0
    word_errors: int = 0
    n_matrix_chars: int = 0
    matrix_char_errors: int = 0
    n_ref_chars: int = 0
    char_errors: int = 0
    n_foreign_ref: int = 0
    n_foreign_spans: int = 0
    n_foreign_chars: int = 0
    foreign_char_errors: int = 0
    foreign_hits: int = 0
    foreign_errors: int = 0
    script_confusions: int = 0
    n_foreign_hyp: int = 0
    foreign_hyp_hits: int = 0
    ref_switches: int = 0
    hyp_switches: int = 0
    switch_hits: int = 0
    markup_switches: int = 0
    markup_hits: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})


def score_pair(
    ref: str,
    hyp: str,
    *,
    langid: LangIdConfig,
    ref_langs: list[str] | None = None,
    hyp_raw: str | None = None,
    markup: MarkupConfig | None = None,
) -> Counts:
    """Счётчики для одной пары эталон/гипотеза (нормализованные, без разметки)

    Args:
        ref_langs: Пословные языки эталона, если уже посчитаны (колонка ``langs``).
        hyp_raw: Гипотеза с токенами разметки — для ``markup_f1``.
    """
    ref_w, hyp_w = ref.split(), hyp.split()
    ref_langs = ref_langs if ref_langs is not None and len(ref_langs) == len(ref_w) else tag_words(ref_w, langid)
    hyp_langs = tag_words(hyp_w, langid)

    c = Counts(n_utts=1, n_ref_words=len(ref_w), n_hyp_words=len(hyp_w),
               n_ref_chars=len(ref), char_errors=edit_distance(ref, hyp))
    ops = align_words(ref_w, hyp_w)

    ref_matrix, hyp_matrix = matrix_words(ref_w, hyp_w, ref_langs, ops)
    c.n_matrix_chars = len(ref_matrix)
    c.matrix_char_errors = edit_distance(ref_matrix, hyp_matrix)

    for ref_span, hyp_span in foreign_spans(ref_w, hyp_w, ref_langs, ops):
        c.n_foreign_spans += 1
        c.n_foreign_chars += len(ref_span)
        c.foreign_char_errors += edit_distance(ref_span, hyp_span)

    # Для каждого слова эталона — сколько слов гипотезы прошло до него:
    # туда в гипотезе «переезжает» точка переключения перед этим словом
    hyp_start = [0] * len(ref_w)
    consumed = 0
    for op, ri, hi in ops:
        if ri is not None:
            hyp_start[ri] = consumed
        if op != "D":
            consumed += 1
        if op == "I":
            continue
        is_foreign = ref_langs[ri] in FOREIGN
        if op != "C":
            c.word_errors += 1
        if is_foreign:
            c.n_foreign_ref += 1
            if op == "C":
                c.foreign_hits += 1
            else:
                c.foreign_errors += 1
                if op == "S" and script_of(hyp_w[hi]) == "arabic":
                    c.script_confusions += 1
    c.word_errors += sum(op == "I" for op, _, _ in ops)

    for op, ri, hi in ops:
        if hi is not None and script_of(hyp_w[hi]) == "latin":
            c.n_foreign_hyp += 1
            c.foreign_hyp_hits += op == "C"

    ref_pts = [hyp_start[p] for p in switch_points(ref_langs)]
    hyp_pts = switch_points(hyp_langs)
    c.ref_switches, c.hyp_switches = len(ref_pts), len(hyp_pts)
    c.switch_hits = _match_points(ref_pts, hyp_pts)

    if hyp_raw is not None and markup is not None and markup.style != "none":
        mk_pts = markup_switch_positions(hyp_raw, markup)
        c.markup_switches = len(mk_pts)
        c.markup_hits = _match_points(ref_pts, mk_pts)
    return c


def _ratio(num: float, den: float, empty: float | None) -> float | None:
    return num / den if den else empty


def _f1(hits: int, n_ref: int, n_hyp: int, empty: float | None) -> float | None:
    """F1 по точкам; если переключений нет ни в эталоне, ни в гипотезе — ``empty``"""
    return 2 * hits / (n_ref + n_hyp) if n_ref + n_hyp else empty


def rates(c: Counts, *, neutral: bool = False) -> dict[str, float | None]:
    """Метрики из счётчиков

    Args:
        neutral: Для награды RL: где метрика не определена (нет вставок / переключений) —
            «идеальное» значение вместо ``None``, чтобы компонент награды не шумел.
    """
    good = 1.0 if neutral else None
    zero = 0.0 if neutral else None
    # Латиницы в гипотезе нет: идеально, если и в эталоне вставок нет
    precision_empty = (1.0 if c.n_foreign_ref == 0 else 0.0) if neutral else None
    return {
        "wer": _ratio(c.word_errors, c.n_ref_words, zero),
        "cer": _ratio(c.char_errors, c.n_ref_chars, zero),
        "cer_matrix": _ratio(c.matrix_char_errors, c.n_matrix_chars, zero),
        "cer_foreign": _ratio(c.foreign_char_errors, c.n_foreign_chars, zero),
        "len_ratio": _ratio(c.n_hyp_words, c.n_ref_words, good),
        "cs_recall": _ratio(c.foreign_hits, c.n_foreign_ref, good),
        "cs_precision": _ratio(c.foreign_hyp_hits, c.n_foreign_hyp, precision_empty),
        "pier": _ratio(c.foreign_errors, c.n_foreign_ref, zero),
        "script_confusion": _ratio(c.script_confusions, c.n_foreign_ref, zero),
        "switch_f1": _f1(c.switch_hits, c.ref_switches, c.hyp_switches, good),
        "markup_f1": _f1(c.markup_hits, c.ref_switches, c.markup_switches, good),
    }


def corpus_metrics(counts: Iterable[Counts]) -> dict:
    """Агрегат по корпусу: метрики считаются по суммам счётчиков (micro-average)"""
    total = sum(counts, Counts())
    return {
        **rates(total),
        "n_utts": total.n_utts,
        "n_ref_words": total.n_ref_words,
        "n_foreign_ref": total.n_foreign_ref,
        "n_foreign_spans": total.n_foreign_spans,
        "n_foreign_chars": total.n_foreign_chars,
        "foreign_char_errors": total.foreign_char_errors,
    }


def counts_to_dict(c: Counts) -> dict[str, int]:
    return asdict(c)


def counts_from_dict(d: dict) -> Counts:
    return Counts(**{f.name: int(d[f.name]) for f in fields(Counts)})
