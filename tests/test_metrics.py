from src.config.schemas import LangIdConfig
from src.evaluation.metrics import align_words, corpus_metrics, rates, score_pair

LANGID = LangIdConfig(latin_backend="heuristic")


def _m(ref: str, hyp: str) -> dict:
    return rates(score_pair(ref, hyp, langid=LANGID))


def test_align_ops():
    ops = [op for op, _, _ in align_words("a b c".split(), "a x c d".split())]
    assert ops == ["C", "S", "C", "I"]


def test_exact_match():
    m = _m("عندي مشكلة في router الجديد", "عندي مشكلة في router الجديد")
    assert m["wer"] == 0 and m["cer_matrix"] == 0 and m["cs_recall"] == 1.0 and m["len_ratio"] == 1.0


def test_transliterated_insertion_not_penalized_in_matrix_cer():
    # Whisper записал вставку арабицей: полный CER страдает, арабская часть — нет
    m = _m("عندي مشكلة في router الجديد", "عندي مشكلة في راوتر الجديد")
    assert m["cer_matrix"] == 0
    assert m["cer"] > 0
    assert m["cs_recall"] == 0 and m["script_confusion"] == 1.0


def test_transliteration_split_into_two_words():
    m = _m("اشتريت laptop امبارح", "اشتريت لاب توب امبارح")
    assert m["cer_matrix"] == 0


def test_dropped_arabic_words_detected():
    m = _m("عندي مشكلة كبيرة في router الجديد", "عندي router الجديد")
    assert m["cer_matrix"] > 0.3
    assert m["len_ratio"] == 0.5


def test_switch_points():
    m = _m("عندي مشكلة في router الجديد", "عندي مشكلة في router الجديد")
    assert m["switch_f1"] == 1.0


def test_foreign_cer_spelling_spaces_and_script():
    assert _m("اهلا router", "اهلا route")["cer_foreign"] == 1 / 6
    assert _m("اهلا laptop هنا", "اهلا lap top هنا")["cer_foreign"] == 1 / 6
    assert _m("اهلا laptop هنا", "اهلا لاب توب هنا")["cer_foreign"] == 7 / 6
    assert _m("اهلا router", "اهلا")["cer_foreign"] == 1
    assert _m("اهلا router", "مرحبا router")["cer_foreign"] == 0


def test_foreign_cer_boundary_insertions_and_no_support():
    assert _m("اهلا هنا", "اهلا test هنا")["cer_foreign"] is None
    assert rates(score_pair("", "test", langid=LANGID), neutral=True)["cer_foreign"] == 0
    assert _m("اهلا هنا test", "اهلا خطأ هنا test")["cer_foreign"] == 0
    assert _m("aaa هنا", "b aaa c هنا")["cer_foreign"] == 4 / 3
    assert _m("one two", "one extra two")["cer_foreign"] == 6 / 7


def test_foreign_cer_respects_reference_spans_and_micro_averages():
    # Не переносим слово через арабскую границу. Пробелы считаем внутри отрезка.
    separated = score_pair("a هنا b", "b هنا a", langid=LANGID)
    mixed = score_pair("a un", "a un", langid=LANGID, ref_langs=["en", "fr"])
    result = corpus_metrics([separated, mixed])
    assert result["n_foreign_spans"] == 3
    assert result["n_foreign_chars"] == 6
    assert result["foreign_char_errors"] == 2
    assert result["cer_foreign"] == 2 / 6
