from typing import Protocol, runtime_checkable

from llama_index.core.schema import NodeWithScore

from src.needs import CardDraft, CardNeed


@runtime_checkable
class Generator(Protocol):
    """Produces CardDraft objects from a CardNeed plus retrieved nodes.

    Implementations live in src/generators/ and are registered via
    GeneratorsProvider. Adding a new generator = new file + new @provide
    + add to the by_kind dict; never edit existing generators.
    """

    kind: str

    def generate(
        self, need: CardNeed, retrieved: list[NodeWithScore]
    ) -> list[CardDraft]: ...
