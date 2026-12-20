"""Tests unitaires du prétraitement NLP multilingue."""

from nlp.preprocessing import (
    MULTILINGUAL_STOPWORDS,
    NEGATION_WORDS,
    extract_hashtags,
    filter_tokens,
    normalize_text_for_nlp,
)


def test_negation_words_are_preserved_in_stopwords() -> None:
    stopwords_set = set(MULTILINGUAL_STOPWORDS)
    for neg in ("not", "no", "never", "pas", "ne", "jamais", "sans", "aucun"):
        assert neg in NEGATION_WORDS
        assert neg not in stopwords_set


def test_extract_hashtags_handles_accents_and_case() -> None:
    text = "Super lancement à #Casablanca ! Qualité au top #Qualité #AI #1"
    assert extract_hashtags(text) == ["casablanca", "qualité", "ai"]


def test_normalize_text_strips_urls_mentions_html_and_keeps_accents() -> None:
    raw = "<b>@BrandSupport</b> Très déçu! Voir https://example.com/item #Batterie\nNull."
    cleaned = normalize_text_for_nlp(raw)
    assert "http" not in cleaned
    assert "@brandsupport" not in cleaned
    assert "<b>" not in cleaned
    assert "très déçu" in cleaned
    assert "batterie" in cleaned


def test_filter_tokens_keeps_negations_and_removes_stopwords() -> None:
    tokens = ["ce", "produit", "n", "est", "pas", "bon", "et", "not", "the", "best", "123"]
    filtered = filter_tokens(tokens)
    assert "pas" in filtered
    assert "not" in filtered
    assert "produit" in filtered
    assert "bon" in filtered
    assert "the" not in filtered
    assert "ce" not in filtered
    assert "123" not in filtered

