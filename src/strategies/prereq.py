"""PrerequisiteStrategy — retrieve struggling cards similar to the need.

Looks at the cards index for cards similar to the query, with high lapses
or low ease (i.e. the user is currently struggling with them). The matching
generator uses these as anchors to produce prerequisite cards.
"""

from __future__ import annotations

from llama_index.core.callbacks import CallbackManager
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle

from src.types import CardsIndex


class _StrugglingFilterRetriever(BaseRetriever):
    """Wrap a base retriever and keep only struggling-card nodes."""

    def __init__(
        self,
        inner: BaseRetriever,
        *,
        min_lapses: int = 3,
        max_ease: int = 2000,
    ) -> None:
        super().__init__(callback_manager=CallbackManager([]))
        self._inner = inner
        self._min_lapses = min_lapses
        self._max_ease = max_ease

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        results = self._inner.retrieve(query_bundle)
        kept: list[NodeWithScore] = []
        for node in results:
            md = node.node.metadata
            lapses = int(md.get("lapses", 0))
            ease = int(md.get("ease", 0))
            is_struggling = lapses >= self._min_lapses or (0 < ease <= self._max_ease)
            if is_struggling:
                kept.append(node)
        return kept


class PrerequisiteStrategy:
    kind: str = "prereq"

    def __init__(
        self,
        cards: CardsIndex,
        *,
        top_k: int = 12,
        min_lapses: int = 3,
        max_ease: int = 2000,
    ) -> None:
        self._cards = cards
        self._top_k = top_k
        self._min_lapses = min_lapses
        self._max_ease = max_ease

    def build_retriever(self) -> BaseRetriever:
        inner = self._cards.as_retriever(similarity_top_k=self._top_k)
        return _StrugglingFilterRetriever(
            inner,
            min_lapses=self._min_lapses,
            max_ease=self._max_ease,
        )
