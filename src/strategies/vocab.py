"""VocabContextStrategy — fuse cards + corpus retrievers with reciprocal-rank dedup.

Used when the need is "give me this word/lemma in fresh contexts": we want
to surface both your existing cards (so we don't duplicate them) and
Tatoeba sentences containing the lemma. QueryFusionRetriever's
reciprocal_rerank mode dedupes by content hash for free.
"""

from __future__ import annotations

from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES

from src.types import CardsIndex, CorpusIndex


class VocabContextStrategy:
    kind: str = "vocab"

    def __init__(
        self,
        cards: CardsIndex,
        corpus: CorpusIndex,
        *,
        per_index_k: int = 8,
        fused_k: int = 10,
    ) -> None:
        self._cards = cards
        self._corpus = corpus
        self._per_index_k = per_index_k
        self._fused_k = fused_k

    def build_retriever(self) -> BaseRetriever:
        cards_retriever = self._cards.as_retriever(similarity_top_k=self._per_index_k)
        corpus_retriever = self._corpus.as_retriever(similarity_top_k=self._per_index_k)
        return QueryFusionRetriever(
            retrievers=[cards_retriever, corpus_retriever],
            similarity_top_k=self._fused_k,
            num_queries=1,
            mode=FUSION_MODES.RECIPROCAL_RANK,
            use_async=False,
        )
