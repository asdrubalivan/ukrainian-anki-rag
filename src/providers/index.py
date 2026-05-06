from dishka import Provider, Scope, provide
from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.duckdb import DuckDBVectorStore

from src.config import Config
from src.types import (
    CardsIndex,
    CardsVectorStore,
    CorpusIndex,
    CorpusVectorStore,
)


class IndexProvider(Provider):
    """Provides embedding model, DuckDB vector stores, and VectorStoreIndex objects.

    Two namespaces (cards, corpus) live in the same DuckDB file as separate tables.
    """

    @provide(scope=Scope.APP)
    def embed_model(self, cfg: Config) -> BaseEmbedding:
        return OpenAIEmbedding(
            model=cfg.embedding_model,
            api_key=cfg.openai_api_key,
        )

    @provide(scope=Scope.APP)
    def cards_vector_store(self, cfg: Config) -> CardsVectorStore:
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        store = DuckDBVectorStore(
            database_name=cfg.duckdb_filename,
            persist_dir=str(cfg.data_dir),
            table_name="cards",
            embed_dim=cfg.embedding_dim,
        )
        return CardsVectorStore(store)

    @provide(scope=Scope.APP)
    def corpus_vector_store(self, cfg: Config) -> CorpusVectorStore:
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        store = DuckDBVectorStore(
            database_name=cfg.duckdb_filename,
            persist_dir=str(cfg.data_dir),
            table_name="corpus",
            embed_dim=cfg.embedding_dim,
        )
        return CorpusVectorStore(store)

    @provide(scope=Scope.APP)
    def cards_index(self, vs: CardsVectorStore, embed: BaseEmbedding) -> CardsIndex:
        index = VectorStoreIndex.from_vector_store(
            vector_store=vs,
            embed_model=embed,
        )
        return CardsIndex(index)

    @provide(scope=Scope.APP)
    def corpus_index(self, vs: CorpusVectorStore, embed: BaseEmbedding) -> CorpusIndex:
        index = VectorStoreIndex.from_vector_store(
            vector_store=vs,
            embed_model=embed,
        )
        return CorpusIndex(index)
