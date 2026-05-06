"""Shared pytest fixtures and mock providers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from anki.collection import Collection
from dishka import Provider, Scope, provide
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.embeddings.mock_embed_model import MockEmbedding

from src.config import Config


# ----------------------------- Anki helpers -----------------------------


def make_fake_card(
    *,
    cid: int = 1,
    nid: int = 1,
    did: int = 1,
    ivl: int = 0,
    factor: int = 0,
    lapses: int = 0,
    reps: int = 0,
    queue: int = 0,
    type_: int = 0,
) -> MagicMock:
    """Create a MagicMock that quacks like an anki.cards.Card."""
    card = MagicMock()
    card.id = cid
    card.nid = nid
    card.did = did
    card.ivl = ivl
    card.factor = factor
    card.lapses = lapses
    card.reps = reps
    card.queue = queue
    card.type = type_
    return card


def make_fake_note(
    *,
    nid: int = 1,
    fields: list[str] | None = None,
    tags: list[str] | None = None,
    card_ids: list[int] | None = None,
) -> MagicMock:
    """Create a MagicMock that quacks like an anki.notes.Note."""
    note = MagicMock()
    note.id = nid
    note.fields = list(fields) if fields is not None else ["front", "back"]
    note.tags = list(tags) if tags is not None else []
    note.card_ids.return_value = list(card_ids) if card_ids is not None else [nid * 10]
    return note


def make_fake_collection(notes_with_cards: list[tuple[MagicMock, list[MagicMock]]]) -> MagicMock:
    """Build a MagicMock Collection backed by the given (note, [cards]) pairs."""
    col = MagicMock()
    notes_by_id = {n.id: n for n, _ in notes_with_cards}
    cards_by_id: dict[int, MagicMock] = {}
    for _, cards in notes_with_cards:
        for c in cards:
            cards_by_id[c.id] = c

    col.find_notes.return_value = list(notes_by_id.keys())
    col.get_note.side_effect = lambda nid: notes_by_id[nid]
    col.get_card.side_effect = lambda cid: cards_by_id[cid]
    col.decks.name.side_effect = lambda did: f"Deck::{did}"
    return col


class MockAnkiProvider(Provider):
    """Provides a fake Collection plus a default Config for tests."""

    def __init__(self, col: Collection | MagicMock | None = None) -> None:
        super().__init__()
        self._col = col if col is not None else make_fake_collection([])

    @provide(scope=Scope.APP)
    def collection(self) -> Collection:
        return self._col  # type: ignore[return-value]

    @provide(scope=Scope.APP)
    def config(self) -> Config:
        return Config()


# ----------------------------- Index helpers ----------------------------


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Iterator[Path]:
    """A clean, per-test data directory."""
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    yield d


@pytest.fixture
def mock_config(tmp_data_dir: Path) -> Config:
    """Config pointing at a tmp data dir with a small embedding dimension.

    A tiny ``embedding_dim`` keeps DuckDB schema fast and the in-memory
    ``MockEmbedding`` cheap.
    """
    return Config(
        data_dir=tmp_data_dir,
        openai_api_key="sk-test-not-used",
        embedding_dim=4,
    )


@pytest.fixture
def mock_embed_model(mock_config: Config) -> BaseEmbedding:
    """Deterministic local embedding model — no network calls."""
    return MockEmbedding(embed_dim=mock_config.embedding_dim)
