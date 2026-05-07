"""PipelineProvider — IngestionPipeline factories, one per namespace.

Each pipeline composes the appropriate transforms plus the shared embedding
model and writes into the namespace's vector store. Pipelines cache by hash
of (node, transform_chain) so re-runs over unchanged documents are no-ops.

Adding a new namespace = new method here. The transforms a namespace uses
can differ; e.g. AnkiHtmlClean is irrelevant for the corpus namespace.
"""

from __future__ import annotations

from typing import NewType

from dishka import Provider, Scope, provide
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline

from src.transforms.anki_html_clean import AnkiHtmlClean
from src.transforms.language_tag import LanguageTag
from src.types import CardsVectorStore, CorpusVectorStore

CardsPipeline = NewType("CardsPipeline", IngestionPipeline)
CorpusPipeline = NewType("CorpusPipeline", IngestionPipeline)


class PipelineProvider(Provider):
    @provide(scope=Scope.APP)
    def cards_pipeline(
        self,
        anki_html_clean: AnkiHtmlClean,
        language_tag: LanguageTag,
        embed: BaseEmbedding,
        vs: CardsVectorStore,
    ) -> CardsPipeline:
        pipeline = IngestionPipeline(
            transformations=[anki_html_clean, language_tag, embed],
            vector_store=vs,
        )
        return CardsPipeline(pipeline)

    @provide(scope=Scope.APP)
    def corpus_pipeline(
        self,
        language_tag: LanguageTag,
        embed: BaseEmbedding,
        vs: CorpusVectorStore,
    ) -> CorpusPipeline:
        pipeline = IngestionPipeline(
            transformations=[language_tag, embed],
            vector_store=vs,
        )
        return CorpusPipeline(pipeline)
