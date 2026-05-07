"""Orchestrator dispatch tests — does it route by need.kind?"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from dishka import Provider, Scope, make_container, provide

from src.generators.base import Generator
from src.needs import CardDraft, CardNeed
from src.orchestrator import fulfill, fulfill_in_container
from src.strategies.base import RetrievalStrategy


class _Recorder:
    def __init__(self, kind: str, draft_text: str) -> None:
        self.kind = kind
        self._draft_text = draft_text
        self.calls: list[CardNeed] = []

    def build_retriever(self) -> Any:
        retriever = MagicMock()
        retriever.retrieve.return_value = []
        return retriever

    def generate(self, need: CardNeed, retrieved: list[Any]) -> list[CardDraft]:
        self.calls.append(need)
        return [CardDraft(front=self._draft_text, back=self._draft_text, source_kind=self.kind)]


class _MockProvider(Provider):
    """Provides exactly two kinds — 'alpha' and 'beta' — so dispatch can be tested."""

    def __init__(self) -> None:
        super().__init__()
        self.alpha = _Recorder("alpha", "A")
        self.beta = _Recorder("beta", "B")

    @provide(scope=Scope.REQUEST)
    def strategies(self) -> dict[str, RetrievalStrategy]:
        return {"alpha": self.alpha, "beta": self.beta}

    @provide(scope=Scope.REQUEST)
    def generators(self) -> dict[str, Generator]:
        return {"alpha": self.alpha, "beta": self.beta}


def test_fulfill_routes_to_correct_kind() -> None:
    p = _MockProvider()
    container = make_container(p)
    need = CardNeed(kind="alpha", query="x")
    drafts = fulfill_in_container(container, need)
    assert len(drafts) == 1
    assert drafts[0].source_kind == "alpha"
    assert p.alpha.calls == [need]
    assert p.beta.calls == []
    container.close()


def test_fulfill_raises_on_unknown_kind() -> None:
    p = _MockProvider()
    container = make_container(p)
    need = CardNeed(kind="nope", query="x")  # type: ignore[arg-type]
    try:
        fulfill_in_container(container, need)
        assert False, "expected KeyError"
    except KeyError as e:
        assert "nope" in str(e)
    finally:
        container.close()


def test_fulfill_pure_function_dispatches() -> None:
    """fulfill is a plain function — no container needed."""
    a = _Recorder("alpha", "A")
    b = _Recorder("beta", "B")
    drafts = fulfill(
        CardNeed(kind="beta", query="x"),
        strategies={"alpha": a, "beta": b},
        generators={"alpha": a, "beta": b},
    )
    assert len(drafts) == 1
    assert drafts[0].source_kind == "beta"
