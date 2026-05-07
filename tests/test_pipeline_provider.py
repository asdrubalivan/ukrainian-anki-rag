"""PipelineProvider — actually run an IngestionPipeline over synthetic docs."""

from __future__ import annotations

from pathlib import Path

import pytest
from dishka import Provider, Scope, make_container, provide
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.schema import Document

from src.config import Config
from src.providers.index import IndexProvider
from src.providers.pipeline import CardsPipeline, CorpusPipeline, PipelineProvider
from src.providers.transforms import TransformsProvider


class _MockEmbedProvider(Provider):
    @provide(scope=Scope.APP, override=True)
    def embed_model(self, cfg: Config) -> BaseEmbedding:
        return MockEmbedding(embed_dim=cfg.embedding_dim)


@pytest.fixture
def tmp_config(tmp_path: Path) -> Config:
    return Config(data_dir=tmp_path / "data", embedding_dim=4, openai_api_key="x")


class _StaticConfigProvider(Provider):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self._cfg = cfg

    @provide(scope=Scope.APP)
    def config(self) -> Config:
        return self._cfg


def test_cards_pipeline_runs(tmp_config: Config) -> None:
    container = make_container(
        _StaticConfigProvider(tmp_config),
        TransformsProvider(),
        IndexProvider(),
        _MockEmbedProvider(),
        PipelineProvider(),
    )
    pipeline = container.get(CardsPipeline)
    docs = [
        Document(
            text="Я люблю українську мову",
            metadata={"nid": 1, "namespace": "cards"},
        )
    ]
    nodes = pipeline.run(documents=docs, show_progress=False)
    assert len(nodes) >= 1
    assert nodes[0].metadata.get("lang") == "uk"
    container.close()


def test_corpus_pipeline_skips_anki_html_clean(tmp_config: Config) -> None:
    container = make_container(
        _StaticConfigProvider(tmp_config),
        TransformsProvider(),
        IndexProvider(),
        _MockEmbedProvider(),
        PipelineProvider(),
    )
    pipeline = container.get(CorpusPipeline)
    # Corpus docs don't get HTML stripped — but the only transform is
    # LanguageTag, which should still tag and pass through.
    docs = [Document(text="Привіт, як справи?", metadata={"namespace": "corpus"})]
    nodes = pipeline.run(documents=docs, show_progress=False)
    assert len(nodes) >= 1
    assert nodes[0].metadata.get("lang") == "uk"
    container.close()
