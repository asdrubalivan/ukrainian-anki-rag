"""dishka Provider exposing the Anki collection to the rest of the system.

Both the resolved `Path` and the live `Collection` are bound at
`Scope.APP`. The collection is expensive to open (Rust backend boot,
SQLite migration check) and is safe to share across the process — its
methods are not thread-safe, but our pipelines run sequentially.
"""

from collections.abc import Iterator
from pathlib import Path

from anki.collection import Collection
from dishka import Provider, Scope, provide

from src.anki.access import open_collection
from src.anki.path_detect import detect_collection_path
from src.config import Config


class AnkiProvider(Provider):
    """Wires `Path -> Collection` for the Anki collection."""

    @provide(scope=Scope.APP)
    def collection_path(self, cfg: Config) -> Path:
        """Resolve the collection path from Config (with auto-detect fallback)."""
        return detect_collection_path(
            profile=cfg.anki_profile,
            override=cfg.anki_collection_path,
        )

    @provide(scope=Scope.APP)
    def collection(self, path: Path) -> Iterator[Collection]:
        """Open the Collection and close it on container teardown.

        Yielding from the provider lets dishka treat this as a
        finalized resource: the `close()` call after `yield` runs when
        the APP scope exits, which avoids leaving the SQLite lock held
        if the container is recreated mid-process (notebooks, tests).
        """
        col = open_collection(path)
        try:
            yield col
        finally:
            col.close()
