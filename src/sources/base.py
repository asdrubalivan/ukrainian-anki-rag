from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from llama_index.core.schema import Document


@runtime_checkable
class Source(Protocol):
    """A source of Documents for ingestion. One Source maps to one namespace.

    Implementations live in src/sources/ and are registered via
    SourcesProvider in src/providers/sources.py. Adding a new Source =
    new file + new @provide method; never edit existing sources.
    """

    namespace: str

    def load(self) -> Iterable[Document]: ...
