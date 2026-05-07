"""Smoke wiring for StrategiesProvider — uses mocked indices."""

from __future__ import annotations

from unittest.mock import MagicMock

from dishka import Provider, Scope, make_container, provide

from src.providers.strategies import StrategiesProvider
from src.strategies.base import RetrievalStrategy
from src.types import CardsIndex, CorpusIndex


class _MockIndicesProvider(Provider):
    @provide(scope=Scope.APP)
    def cards_index(self) -> CardsIndex:
        idx = MagicMock()
        idx.as_retriever.return_value = MagicMock()
        return CardsIndex(idx)

    @provide(scope=Scope.APP)
    def corpus_index(self) -> CorpusIndex:
        idx = MagicMock()
        idx.as_retriever.return_value = MagicMock()
        return CorpusIndex(idx)


def test_strategies_by_kind_has_all_three_kinds() -> None:
    container = make_container(_MockIndicesProvider(), StrategiesProvider())
    with container() as ctx:
        by_kind = ctx.get(dict[str, RetrievalStrategy])
    assert set(by_kind.keys()) == {"grammar", "vocab", "prereq"}
    container.close()


def test_grammar_strategy_returns_empty_retriever() -> None:
    container = make_container(_MockIndicesProvider(), StrategiesProvider())
    with container() as ctx:
        by_kind = ctx.get(dict[str, RetrievalStrategy])
        retriever = by_kind["grammar"].build_retriever()
        nodes = retriever.retrieve("any query")
    assert nodes == []
    container.close()
