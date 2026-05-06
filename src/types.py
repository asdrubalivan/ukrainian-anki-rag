from typing import NewType

from llama_index.core import VectorStoreIndex

CardsIndex = NewType("CardsIndex", VectorStoreIndex)
CorpusIndex = NewType("CorpusIndex", VectorStoreIndex)
