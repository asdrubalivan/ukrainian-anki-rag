"""Tests for `src.anki.access`.

We exercise both real and mocked collections:

* `iter_cards` and `find_struggling` use a real, empty `Collection`
  built in `tmp_path` plus a couple of hand-crafted notes. This proves
  the field/tag/SRS plumbing matches the Anki 25.x API we coded against.
* `add_tags_to_notes` uses a real collection too — the bulk_add op is
  the most likely place for a future API drift, so a mock would hide
  exactly the regression we care about.
* `open_collection` lock-error handling uses a mock because the real
  DBError text is what we already keyed off in the implementation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from src.anki import access
from src.anki.access import (
    CardSummary,
    add_tags_to_notes,
    find_struggling,
    iter_cards,
    open_collection,
)


def _make_real_collection(tmp_path: Path):  # type: ignore[no-untyped-def]
    """Create a fresh on-disk collection with two Basic notes."""
    from anki.collection import Collection

    col_path = tmp_path / "test.anki2"
    col = Collection(str(col_path))

    basic = col.models.by_name("Basic")
    assert basic is not None

    note1 = col.new_note(basic)
    note1.fields = ["front 1", "back 1"]
    note1.tags = ["existing"]
    col.add_note(note1, deck_id=1)

    note2 = col.new_note(basic)
    note2.fields = ["front 2", "back 2"]
    col.add_note(note2, deck_id=1)

    # Hand-tune the SRS metrics on note1's card so find_struggling can
    # discriminate between the two.
    cards1 = note1.cards()
    assert cards1, "expected the note to have at least one card"
    card = cards1[0]
    card.lapses = 5
    card.factor = 1500
    card.ivl = 10
    card.due = 100
    col.update_card(card)

    return col, note1.id, note2.id, int(card.id)


class TestIterCards:
    def test_returns_summaries_for_all_cards(self, tmp_path: Path) -> None:
        col, nid1, nid2, _ = _make_real_collection(tmp_path)
        try:
            summaries = list(iter_cards(col))
            assert len(summaries) == 2
            by_note = {s.note_id: s for s in summaries}
            assert by_note[nid1].front == "front 1"
            assert by_note[nid1].back == "back 1"
            assert by_note[nid1].tags == ["existing"]
            assert by_note[nid1].deck_name == "Default"
            assert by_note[nid1].lapses == 5
            assert by_note[nid1].ease == 1500
            assert by_note[nid2].front == "front 2"
        finally:
            col.close()

    def test_deck_filter(self, tmp_path: Path) -> None:
        col, _, _, _ = _make_real_collection(tmp_path)
        try:
            assert len(list(iter_cards(col, deck="Default"))) == 2
            assert list(iter_cards(col, deck="Nonexistent")) == []
        finally:
            col.close()


class TestFindStruggling:
    def test_threshold_lapses(self, tmp_path: Path) -> None:
        col, nid1, _, _ = _make_real_collection(tmp_path)
        try:
            struggling = find_struggling(col, min_lapses=3, max_ease=0)
            assert [s.note_id for s in struggling] == [nid1]
        finally:
            col.close()

    def test_threshold_ease(self, tmp_path: Path) -> None:
        col, nid1, _, _ = _make_real_collection(tmp_path)
        try:
            # min_lapses high enough to not match by lapses; ease 1500
            # falls under the 2000 cutoff.
            struggling = find_struggling(col, min_lapses=999, max_ease=2000)
            assert [s.note_id for s in struggling] == [nid1]
        finally:
            col.close()

    def test_no_match(self, tmp_path: Path) -> None:
        col, _, _, _ = _make_real_collection(tmp_path)
        try:
            struggling = find_struggling(col, min_lapses=999, max_ease=0)
            assert struggling == []
        finally:
            col.close()


class TestAddTags:
    def test_adds_and_persists(self, tmp_path: Path) -> None:
        col, nid1, nid2, _ = _make_real_collection(tmp_path)
        try:
            add_tags_to_notes(col, [nid1, nid2], ["uar:auto", "needs-review"])
            n1 = col.get_note(nid1)
            n2 = col.get_note(nid2)
            assert "uar:auto" in n1.tags
            assert "needs-review" in n1.tags
            assert "existing" in n1.tags  # pre-existing preserved
            assert "uar:auto" in n2.tags
        finally:
            col.close()

    def test_no_op_when_empty(self, mocker: MockerFixture) -> None:
        col = mocker.MagicMock()
        add_tags_to_notes(col, [], ["x"])
        col.tags.bulk_add.assert_not_called()
        add_tags_to_notes(col, [1], [])
        col.tags.bulk_add.assert_not_called()

    def test_joins_tags_with_space(self, mocker: MockerFixture) -> None:
        col = mocker.MagicMock()
        add_tags_to_notes(col, [42, 43], ["foo", "bar"])
        col.tags.bulk_add.assert_called_once_with([42, 43], "foo bar")


class TestOpenCollection:
    def test_lock_error_translated(
        self, mocker: MockerFixture, tmp_path: Path
    ) -> None:
        from anki.errors import DBError

        ctor = mocker.patch("anki.collection.Collection")
        # DBError's signature requires positional args beyond `message`
        # in Anki 25.x. We pass them explicitly so the test stays
        # honest about the real exception shape.
        ctor.side_effect = DBError(
            "Anki already open, or media currently syncing.", None, None, None
        )
        with pytest.raises(RuntimeError, match="Close the Anki desktop app"):
            open_collection(tmp_path / "x.anki2")

    def test_other_db_error_propagates(
        self, mocker: MockerFixture, tmp_path: Path
    ) -> None:
        from anki.errors import DBError

        ctor = mocker.patch("anki.collection.Collection")
        ctor.side_effect = DBError("schema corrupt", None, None, None)
        with pytest.raises(DBError, match="schema corrupt"):
            open_collection(tmp_path / "x.anki2")

    def test_real_open_round_trip(self, tmp_path: Path) -> None:
        col_path = tmp_path / "real.anki2"
        # Pre-create with the raw API, close, then open via our helper.
        from anki.collection import Collection

        Collection(str(col_path)).close()
        col = open_collection(col_path)
        try:
            # Smoke: the default deck is always present.
            assert col.decks.name(1) == "Default"
        finally:
            col.close()


class TestCardSummaryShape:
    def test_is_frozen(self) -> None:
        cs = CardSummary(
            note_id=1,
            card_id=2,
            front="f",
            back="b",
            tags=["t"],
            lapses=0,
            ease=2500,
            interval=1,
            due=0,
            deck_name="Default",
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            cs.front = "x"  # type: ignore[misc]


def test_module_exports() -> None:
    """Sanity: public re-exports stay stable for downstream importers."""
    from src.anki import (
        CardSummary as Re1,
    )
    from src.anki import (
        add_tags_to_notes as Re2,
    )
    from src.anki import (
        find_struggling as Re3,
    )
    from src.anki import (
        iter_cards as Re4,
    )
    from src.anki import (
        open_collection as Re5,
    )

    assert Re1 is access.CardSummary
    assert Re2 is access.add_tags_to_notes
    assert Re3 is access.find_struggling
    assert Re4 is access.iter_cards
    assert Re5 is access.open_collection
