"""SourcesProvider — wires the Source implementations into the DI container.

Exposes the concrete Source classes (AnkiCollectionSource, TatoebaSource)
plus an aggregated `list[Source]` for layers that want to iterate over
*every* source generically (e.g. the ingestion pipeline).
"""

from __future__ import annotations

from anki.collection import Collection
from dishka import Provider, Scope, provide

from src.config import Config
from src.sources.anki_source import AnkiCollectionSource
from src.sources.base import Source
from src.sources.tatoeba_source import TatoebaSource


class SourcesProvider(Provider):
    """Provides Source instances. All scoped to APP — Sources are stateless."""

    @provide(scope=Scope.APP)
    def anki_source(self, col: Collection) -> AnkiCollectionSource:
        return AnkiCollectionSource(col)

    @provide(scope=Scope.APP)
    def tatoeba_source(self, cfg: Config) -> TatoebaSource:
        return TatoebaSource(cfg.tatoeba_tsv_path)

    @provide(scope=Scope.APP)
    def all_sources(
        self,
        anki: AnkiCollectionSource,
        tatoeba: TatoebaSource,
    ) -> list[Source]:
        return [anki, tatoeba]
