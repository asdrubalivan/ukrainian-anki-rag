"""Smoke test: build_container() from src/di.py composes without errors.

Uses MagicMock for the Anki Collection (so we don't need a real
collection.anki2) and a no-key Config (so generators stay no-op).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from anki.collection import Collection
from dishka import Provider, Scope, make_container, provide
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.embeddings.mock_embed_model import MockEmbedding

from src.config import Config
from src.generators.base import Generator
from src.providers.generators import GeneratorsProvider
from src.providers.index import IndexProvider
from src.providers.pipeline import PipelineProvider
from src.providers.sources import SourcesProvider
from src.providers.strategies import StrategiesProvider
from src.providers.transforms import TransformsProvider
from src.strategies.base import RetrievalStrategy


class _TestRootProvider(Provider):
    """Stand-in for AnkiProvider — avoids touching the real filesystem."""

    def __init__(self, data_dir: Path) -> None:
        super().__init__()
        self._data_dir = data_dir

    @provide(scope=Scope.APP)
    def config(self) -> Config:
        return Config(
            data_dir=self._data_dir,
            embedding_dim=4,
            openai_api_key="x",
            anthropic_api_key=None,
        )

    @provide(scope=Scope.APP)
    def collection(self) -> Collection:
        col = MagicMock()
        col.find_notes.return_value = []
        return col  # type: ignore[no-any-return]


class _MockEmbedProvider(Provider):
    @provide(scope=Scope.APP, override=True)
    def embed_model(self, cfg: Config) -> BaseEmbedding:
        return MockEmbedding(embed_dim=cfg.embedding_dim)


def test_full_container_resolves_strategies_and_generators(tmp_path: Path) -> None:
    container = make_container(
        _TestRootProvider(tmp_path),
        SourcesProvider(),
        TransformsProvider(),
        IndexProvider(),
        _MockEmbedProvider(),
        PipelineProvider(),
        StrategiesProvider(),
        GeneratorsProvider(),
    )
    with container() as ctx:
        strategies = ctx.get(dict[str, RetrievalStrategy])
        generators = ctx.get(dict[str, Generator])
    assert set(strategies.keys()) == {"grammar", "vocab", "prereq"}
    assert set(generators.keys()) == {"grammar", "vocab", "prereq"}
    container.close()
