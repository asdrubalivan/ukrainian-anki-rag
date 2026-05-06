"""Dishka provider for the transforms layer.

Each transform is exposed as a ``Scope.APP`` provision. The default
``PatternAnnotate`` is constructed with ``llm=None`` so it is a strict
no-op; tests/notebooks override this provider with a mock client.
"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from src.transforms.anki_html_clean import AnkiHtmlClean
from src.transforms.language_tag import LanguageTag
from src.transforms.pattern_annotate import PatternAnnotate


class TransformsProvider(Provider):
    @provide(scope=Scope.APP)
    def anki_html_clean(self) -> AnkiHtmlClean:
        return AnkiHtmlClean()

    @provide(scope=Scope.APP)
    def language_tag(self) -> LanguageTag:
        return LanguageTag()

    @provide(scope=Scope.APP)
    def pattern_annotate(self) -> PatternAnnotate:
        return PatternAnnotate(llm=None)
