"""Tests for SourcesProvider — the dishka wiring layer."""

from __future__ import annotations

from dishka import make_container

from src.providers.sources import SourcesProvider
from src.sources.anki_source import AnkiCollectionSource
from src.sources.base import Source
from src.sources.tatoeba_source import TatoebaSource
from tests.conftest import MockAnkiProvider, make_fake_card, make_fake_collection, make_fake_note


def _build_container():
    notes = [
        (
            make_fake_note(nid=1, fields=["a", "b"], tags=["x"], card_ids=[10]),
            [make_fake_card(cid=10, nid=1, did=1)],
        ),
    ]
    col = make_fake_collection(notes)
    return make_container(MockAnkiProvider(col=col), SourcesProvider())


def test_container_provides_concrete_sources() -> None:
    container = _build_container()
    try:
        anki = container.get(AnkiCollectionSource)
        tatoeba = container.get(TatoebaSource)

        assert isinstance(anki, AnkiCollectionSource)
        assert isinstance(tatoeba, TatoebaSource)
        assert anki.namespace == "cards"
        assert tatoeba.namespace == "corpus"
    finally:
        container.close()


def test_container_provides_aggregated_source_list() -> None:
    container = _build_container()
    try:
        sources = container.get(list[Source])

        assert len(sources) == 2
        namespaces = {s.namespace for s in sources}
        assert namespaces == {"cards", "corpus"}
    finally:
        container.close()


def test_anki_source_loads_via_container() -> None:
    container = _build_container()
    try:
        anki = container.get(AnkiCollectionSource)
        docs = list(anki.load())
        assert len(docs) == 1
        assert docs[0].metadata["nid"] == 1
    finally:
        container.close()
