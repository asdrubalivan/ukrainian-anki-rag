"""Tests for ``src.providers.index.IndexProvider``.

These tests:
  * never hit the real OpenAI API (``MockEmbedding`` overrides ``embed_model``),
  * use a tmp directory for the DuckDB file, and
  * confirm that the cards/corpus indices are distinct objects backed by
    distinct DuckDB tables in the same database file.
"""

from pathlib import Path

import duckdb
import pytest
from dishka import Provider, Scope, make_container, provide
from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.schema import TextNode

from src.config import Config
from src.providers.index import IndexProvider
from src.types import (
    CardsIndex,
    CardsVectorStore,
    CorpusIndex,
    CorpusVectorStore,
)


class _ConfigProvider(Provider):
    """Tiny helper that injects a pre-built ``Config`` into the container."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self._cfg = cfg

    @provide(scope=Scope.APP)
    def cfg(self) -> Config:
        return self._cfg


class MockIndexProvider(Provider):
    """Override that swaps the OpenAI embedding for ``MockEmbedding``.

    Composed *after* ``IndexProvider`` with ``override=True`` so dishka
    resolves the mock for any downstream dependency on ``BaseEmbedding``
    (e.g. ``cards_index`` / ``corpus_index``) — keeping every test offline.
    """

    @provide(scope=Scope.APP, override=True)
    def embed_model(self, cfg: Config) -> BaseEmbedding:
        return MockEmbedding(embed_dim=cfg.embedding_dim)


@pytest.fixture
def container(mock_config: Config):
    """A dishka container with a mocked embedding model and the real provider."""
    c = make_container(
        _ConfigProvider(mock_config),
        IndexProvider(),
        MockIndexProvider(),
    )
    yield c
    c.close()


def test_embed_model_is_mocked(container) -> None:
    embed = container.get(BaseEmbedding)
    assert isinstance(embed, MockEmbedding)


def test_cards_and_corpus_vector_stores_are_distinct(container) -> None:
    cards_vs = container.get(CardsVectorStore)
    corpus_vs = container.get(CorpusVectorStore)
    assert cards_vs is not corpus_vs
    # DuckDBVectorStore exposes the table_name via the public attr/kwargs.
    # Use object identity as the primary signal; table introspection happens
    # in the persistence-roundtrip test below.


def test_cards_and_corpus_indices_resolve_distinctly(container) -> None:
    cards = container.get(CardsIndex)
    corpus = container.get(CorpusIndex)
    assert isinstance(cards, VectorStoreIndex)
    assert isinstance(corpus, VectorStoreIndex)
    assert cards is not corpus
    # They are backed by different vector stores.
    assert cards.vector_store is not corpus.vector_store


def test_indices_singleton_within_container(container) -> None:
    """``Scope.APP`` providers must return the same instance on repeat lookup."""
    a = container.get(CardsIndex)
    b = container.get(CardsIndex)
    assert a is b


def test_inserting_nodes_creates_both_tables(container, mock_config: Config) -> None:
    """End-to-end smoke: write a node into each index, confirm both tables exist."""
    cards = container.get(CardsIndex)
    corpus = container.get(CorpusIndex)

    cards.insert_nodes([TextNode(text="вітаю світ", id_="c1")])
    corpus.insert_nodes([TextNode(text="hello world", id_="x1")])

    db_path: Path = mock_config.duckdb_path
    assert db_path.exists(), f"DuckDB file should be persisted at {db_path}"

    # The vector store keeps the only writable handle to the DuckDB file —
    # introspect tables through it instead of opening a second connection.
    cards_vs = container.get(CardsVectorStore)
    tables = {row[0] for row in cards_vs.client.execute("SHOW TABLES").fetchall()}
    assert "cards" in tables, f"expected 'cards' table, got {tables}"
    assert "corpus" in tables, f"expected 'corpus' table, got {tables}"

    # Sanity: also confirm the DuckDB vector store reflects the inserted row.
    n_cards = cards_vs.client.execute("SELECT COUNT(*) FROM cards").fetchone()
    assert n_cards is not None and n_cards[0] >= 1


def test_duckdb_module_smoke(tmp_data_dir: Path) -> None:
    """Independent sanity check that ``duckdb.connect`` works on a fresh file.

    Guards the imports we declare at the top of this module against silent
    drift from the vector-store package.
    """
    p = tmp_data_dir / "smoke.duckdb"
    con = duckdb.connect(str(p))
    try:
        con.execute("CREATE TABLE t(x INT)")
        assert con.execute("SHOW TABLES").fetchall() == [("t",)]
    finally:
        con.close()
