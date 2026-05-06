"""Shared pytest fixtures.

These fixtures supply isolated tmp directories, a Config bound to the tmp dir,
and a mocked embedding model so tests never hit the real OpenAI API.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.embeddings.mock_embed_model import MockEmbedding

from src.config import Config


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
