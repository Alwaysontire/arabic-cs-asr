from src.config.schemas import LangIdConfig, MarkupConfig, NormalizeConfig
from src.text.langid import cs_stats, tag_words
from src.text.markup import apply_markup, clean_decoded, markup_switch_positions, strip_markup
from src.text.normalize import normalize_text

LANGID = LangIdConfig(latin_backend="heuristic")


def test_normalize_arabic_and_latin():
    text = "أَهلاً، الـ Router مش شغال! l'ordinateur ٣ مرات"
    assert normalize_text(text, NormalizeConfig()) == "اهلا ال router مش شغال l'ordinateur 3 مرات"


def test_tag_words_spans_and_french():
    words = "عندي مشكلة في le réseau ديما و router".split()
    assert tag_words(words, LANGID) == ["ar", "ar", "ar", "fr", "fr", "ar", "ar", "en"]


def test_digits_inherit_language():
    assert tag_words("عندي 3 laptops".split(), LANGID) == ["ar", "ar", "en"]


def test_cs_stats():
    stats = cs_stats(["ar", "ar", "en", "ar"])
    assert stats["n_switches"] == 2 and stats["cs_ratio"] == 0.25


def test_markup_roundtrip():
    words = "عندي مشكلة في the router الجديد".split()
    langs = tag_words(words, LANGID)
    span = MarkupConfig(style="span")
    marked = apply_markup(words, langs, span)
    assert marked == "عندي مشكلة في <|cs_en|> the router <|cs_end|> الجديد"
    assert strip_markup(marked, span) == " ".join(words)
    assert markup_switch_positions(marked, span) == [3, 5]
    assert apply_markup(words, langs, MarkupConfig(style="switch")) == "عندي مشكلة في <|cs|> the router <|cs|> الجديد"


def test_clean_decoded_keeps_markup():
    raw = "<|startoftranscript|><|ar|><|transcribe|><|notimestamps|> عندي <|cs|> router<|endoftext|>"
    assert clean_decoded(raw, ["<|cs|>"]) == "عندي <|cs|> router"
