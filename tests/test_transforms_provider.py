"""Tests for TransformsProvider wiring."""

from dishka import make_container

from src.providers.transforms import TransformsProvider
from src.transforms.anki_html_clean import AnkiHtmlClean
from src.transforms.language_tag import LanguageTag
from src.transforms.pattern_annotate import PatternAnnotate


def test_provider_resolves_each_transform_type() -> None:
    container = make_container(TransformsProvider())
    try:
        assert isinstance(container.get(AnkiHtmlClean), AnkiHtmlClean)
        assert isinstance(container.get(LanguageTag), LanguageTag)
        annotate = container.get(PatternAnnotate)
        assert isinstance(annotate, PatternAnnotate)
        # Default provision is a no-op (no LLM client).
        assert annotate.llm is None
    finally:
        container.close()


def test_provider_returns_singletons_within_app_scope() -> None:
    container = make_container(TransformsProvider())
    try:
        a1 = container.get(AnkiHtmlClean)
        a2 = container.get(AnkiHtmlClean)
        assert a1 is a2
    finally:
        container.close()
