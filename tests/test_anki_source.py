"""Tests for AnkiCollectionSource."""

from __future__ import annotations

from src.sources.anki_source import FIELD_SEPARATOR, AnkiCollectionSource
from tests.conftest import make_fake_card, make_fake_collection, make_fake_note


def test_namespace_is_cards() -> None:
    assert AnkiCollectionSource.namespace == "cards"


def test_yields_one_document_per_note() -> None:
    notes = [
        (
            make_fake_note(nid=1, fields=["foo", "bar"], tags=["t1"], card_ids=[10, 11]),
            [
                make_fake_card(cid=10, nid=1, did=42, ivl=5, factor=2200, lapses=3),
                make_fake_card(cid=11, nid=1, did=42, ivl=8, factor=2500, lapses=1),
            ],
        ),
        (
            make_fake_note(nid=2, fields=["x", ""], tags=[], card_ids=[20]),
            [make_fake_card(cid=20, nid=2, did=99, ivl=0, factor=0, lapses=0)],
        ),
    ]
    col = make_fake_collection(notes)
    src = AnkiCollectionSource(col)

    docs = list(src.load())

    assert len(docs) == 2

    d1 = docs[0]
    assert d1.text == f"foo{FIELD_SEPARATOR}bar"
    assert d1.metadata["nid"] == 1
    assert d1.metadata["tags"] == ["t1"]
    # Worst-card: max lapses, min ease, min interval (>0).
    assert d1.metadata["lapses"] == 3
    assert d1.metadata["ease"] == 2200
    assert d1.metadata["interval"] == 5
    assert d1.metadata["deck"] == "Deck::42"

    d2 = docs[1]
    # Empty fields are skipped in the joined text.
    assert d2.text == "x"
    assert d2.metadata["nid"] == 2
    assert d2.metadata["tags"] == []
    assert d2.metadata["ease"] == 0
    assert d2.metadata["interval"] == 0
    assert d2.metadata["deck"] == "Deck::99"


def test_handles_note_with_no_cards() -> None:
    note = make_fake_note(nid=7, fields=["only"], tags=[], card_ids=[])
    col = make_fake_collection([(note, [])])
    src = AnkiCollectionSource(col)

    docs = list(src.load())

    assert len(docs) == 1
    assert docs[0].metadata["lapses"] == 0
    assert docs[0].metadata["ease"] == 0
    assert docs[0].metadata["interval"] == 0
    assert docs[0].metadata["deck"] == ""


def test_load_is_iterable_lazy() -> None:
    """`load()` must return an iterable (Source Protocol contract)."""
    notes = [
        (
            make_fake_note(nid=1, fields=["a"], card_ids=[10]),
            [make_fake_card(cid=10, nid=1, did=1)],
        ),
    ]
    col = make_fake_collection(notes)
    src = AnkiCollectionSource(col)

    it = iter(src.load())
    first = next(it)
    assert first.text == "a"
