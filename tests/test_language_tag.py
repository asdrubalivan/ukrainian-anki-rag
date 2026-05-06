"""Tests for LanguageTag."""

from llama_index.core.schema import Document

from src.transforms.language_tag import LanguageTag


def test_tags_cyrillic_text_as_uk_and_drops_latin() -> None:
    transform = LanguageTag()
    docs = [
        Document(text="Привіт світ", metadata={}),
        Document(text="hello world", metadata={}),
        Document(text="Доброго ранку!", metadata={}),
    ]
    out = transform(docs)
    assert len(out) == 2
    assert all(node.metadata["lang"] == "uk" for node in out)


def test_respects_existing_lang_metadata() -> None:
    transform = LanguageTag()
    docs = [
        Document(text="Привіт", metadata={"lang": "other"}),
        Document(text="hello", metadata={"lang": "uk"}),
    ]
    out = transform(docs)
    # The pre-tagged "other" is dropped, the pre-tagged "uk" survives even
    # though its content is Latin.
    assert len(out) == 1
    assert out[0].get_content() == "hello"
    assert out[0].metadata["lang"] == "uk"


def test_filters_empty_string_as_other() -> None:
    transform = LanguageTag()
    out = transform([Document(text="", metadata={})])
    assert out == []
