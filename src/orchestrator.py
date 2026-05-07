"""Orchestrator — the only function that touches the full retrieval+generation flow.

`fulfill(need)` looks up the right strategy and generator by `need.kind`,
runs retrieval, hands the nodes to the generator, and returns the drafts.
Adding a new kind = register a new strategy + generator, no edits here.
"""

from __future__ import annotations

from dishka import Container

from src.generators.base import Generator
from src.needs import CardDraft, CardNeed
from src.strategies.base import RetrievalStrategy


def fulfill(
    need: CardNeed,
    strategies: dict[str, RetrievalStrategy],
    generators: dict[str, Generator],
) -> list[CardDraft]:
    """Route a `CardNeed` to its registered strategy + generator.

    Caller resolves dependencies from the dishka container (see
    `fulfill_in_container`). Adding a new `kind` requires no edits here.
    """
    if need.kind not in strategies:
        raise KeyError(f"No retrieval strategy registered for kind={need.kind!r}")
    if need.kind not in generators:
        raise KeyError(f"No generator registered for kind={need.kind!r}")
    strategy = strategies[need.kind]
    generator = generators[need.kind]
    retriever = strategy.build_retriever()
    nodes = retriever.retrieve(need.query)
    return generator.generate(need, nodes)


def fulfill_in_container(container: Container, need: CardNeed) -> list[CardDraft]:
    """Convenience: open a request scope, resolve dispatch dicts, run fulfill."""
    with container() as ctx:
        strategies = ctx.get(dict[str, RetrievalStrategy])
        generators = ctx.get(dict[str, Generator])
        return fulfill(need, strategies, generators)


__all__ = ["fulfill", "fulfill_in_container"]
