"""StrategiesProvider — wires the RetrievalStrategy implementations.

Adds the dispatch dict `dict[str, RetrievalStrategy]` consumed by the
orchestrator. Adding a new strategy = new file + new @provide method +
include it in `by_kind`.
"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from src.strategies.base import RetrievalStrategy
from src.strategies.grammar import GrammarTargetStrategy
from src.strategies.prereq import PrerequisiteStrategy
from src.strategies.vocab import VocabContextStrategy
from src.types import CardsIndex, CorpusIndex


class StrategiesProvider(Provider):
    @provide(scope=Scope.REQUEST)
    def grammar(self) -> GrammarTargetStrategy:
        return GrammarTargetStrategy()

    @provide(scope=Scope.REQUEST)
    def vocab(self, cards: CardsIndex, corpus: CorpusIndex) -> VocabContextStrategy:
        return VocabContextStrategy(cards, corpus)

    @provide(scope=Scope.REQUEST)
    def prereq(self, cards: CardsIndex) -> PrerequisiteStrategy:
        return PrerequisiteStrategy(cards)

    @provide(scope=Scope.REQUEST)
    def by_kind(
        self,
        grammar: GrammarTargetStrategy,
        vocab: VocabContextStrategy,
        prereq: PrerequisiteStrategy,
    ) -> dict[str, RetrievalStrategy]:
        return {s.kind: s for s in (grammar, vocab, prereq)}
