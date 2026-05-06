from typing import NewType

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.duckdb import DuckDBVectorStore

CardsIndex = NewType("CardsIndex", VectorStoreIndex)
CorpusIndex = NewType("CorpusIndex", VectorStoreIndex)

CardsVectorStore = NewType("CardsVectorStore", DuckDBVectorStore)
CorpusVectorStore = NewType("CorpusVectorStore", DuckDBVectorStore)
