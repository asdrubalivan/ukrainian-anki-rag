"""Tests for AnkiHtmlClean."""

from llama_index.core.schema import Document

from src.transforms.anki_html_clean import AnkiHtmlClean


def test_strips_html_sound_and_collapses_whitespace() -> None:
    transform = AnkiHtmlClean()
    doc = Document(
        text="<b>hello</b> [sound:foo.mp3] world", metadata={"nid": 1}
    )
    out = transform([doc])
    assert len(out) == 1
    assert out[0].get_content() == "hello world"


def test_strips_image_tags_and_bracketed_image_refs() -> None:
    transform = AnkiHtmlClean()
    doc = Document(
        text='<img src="paste-1.png"> Привіт [img:other.jpg]   світ',
        metadata={"namespace": "cards"},
    )
    out = transform([doc])
    assert out[0].get_content() == "Привіт світ"


def test_only_applies_to_card_nodes() -> None:
    transform = AnkiHtmlClean()
    raw_text = "<b>raw</b> [sound:x.mp3]"
    doc = Document(text=raw_text, metadata={"namespace": "corpus"})
    out = transform([doc])
    # Corpus nodes must be untouched.
    assert out[0].get_content() == raw_text


def test_applies_when_nid_present_even_without_namespace() -> None:
    transform = AnkiHtmlClean()
    doc = Document(text="<i>hi</i>", metadata={"nid": 42})
    out = transform([doc])
    assert out[0].get_content() == "hi"
