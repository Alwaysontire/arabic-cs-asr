from src.config.schemas import LangIdConfig
from src.evaluation.metrics import align_words, rates, score_pair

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
