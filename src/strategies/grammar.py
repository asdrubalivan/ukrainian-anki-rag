"""GrammarTargetStrategy — no retrieval, the LLM generates directly.

For card needs that target a specific grammar pattern (e.g. "instrumental
case"), retrieving similar cards from your collection rarely helps:
the LLM has stronger priors on grammar generation than your corpus does
on grammar coverage. So this strategy returns an empty-result retriever;
the matching `OpenAIDirect` generator does the work.
"""

from __future__ import annotations

from llama_index.core.callbacks import CallbackManager
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle


class _EmptyRetriever(BaseRetriever):
    def __init__(self) -> None:
        super().__init__(callback_manager=CallbackManager([]))

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return []


class GrammarTargetStrategy:
    kind: str = "grammar"

    def build_retriever(self) -> BaseRetriever:
        return _EmptyRetriever()
