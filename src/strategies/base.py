from typing import Protocol, runtime_checkable

from llama_index.core.retrievers import BaseRetriever


@runtime_checkable
class RetrievalStrategy(Protocol):
    """Maps a CardNeed.kind to a configured BaseRetriever.

    Implementations live in src/strategies/ and are registered via
    StrategiesProvider. Adding a new strategy = new file + new @provide
    + add to the by_kind dict; never edit existing strategies.
    """

    kind: str

    def build_retriever(self) -> BaseRetriever: ...
