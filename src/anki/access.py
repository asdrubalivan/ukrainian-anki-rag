"""Thin wrapper around `anki.collection.Collection`.

This module is the only place in the codebase that imports the `anki`
package directly. Everything downstream consumes `CardSummary` dataclass
instances. Field text is returned raw — HTML stripping is the
transforms layer's responsibility (`src/transforms/anki_html_clean.py`).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anki.cards import CardId
    from anki.collection import Collection
    from anki.notes import NoteId


@dataclass(frozen=True)
class CardSummary:
    """A read-only snapshot of one Anki card joined with its note.

    The fields here are the union of what the strategy/generator layers
    need: identifiers (`note_id`, `card_id`), the raw front/back text,
    the note's tag list, and the SRS metrics used by `find_struggling`.
    `front` and `back` are field 0 and field 1 of the note — Anki's
    convention for Basic note types and the closest universal mapping
    for cloze-only types.
    """

    note_id: int
    card_id: int
    front: str
    back: str
    tags: list[str]
    lapses: int
    ease: int
    interval: int
    due: int
    deck_name: str


def open_collection(path: Path) -> Collection:
    """Open `collection.anki2` and surface a friendly error on lock.

    Anki's GUI holds an exclusive SQLite lock; the underlying error is
    a `DBError` with text "Anki already open, or media currently
    syncing." We convert that into `RuntimeError` with a clearer hint.
    """
    # Imported lazily so importing this module doesn't pay the (slow)
    # cost of loading Anki's protobuf/Rust backend.
    from anki.collection import Collection
    from anki.errors import DBError

    try:
        return Collection(str(path))
    except DBError as exc:
        message = str(exc).lower()
        if "already open" in message or "locked" in message:
            raise RuntimeError(
                f"Could not open Anki collection at {path}: it appears to be "
                "in use. Close the Anki desktop app and try again."
            ) from exc
        raise


def _build_summary(col: Collection, card_id: int) -> CardSummary:
    """Assemble a `CardSummary` from a card id, joining with the note."""
    from anki.cards import CardId

    card = col.get_card(CardId(card_id))
    note = col.get_note(card.nid)
    fields = list(note.fields)
    front = fields[0] if len(fields) >= 1 else ""
    back = fields[1] if len(fields) >= 2 else ""
    deck_name = col.decks.name(card.did)
    return CardSummary(
        note_id=int(note.id),
        card_id=int(card.id),
        front=front,
        back=back,
        tags=list(note.tags),
        lapses=int(card.lapses),
        ease=int(card.factor),
        interval=int(card.ivl),
        due=int(card.due),
        deck_name=deck_name,
    )


def iter_cards(col: Collection, deck: str | None = None) -> Iterator[CardSummary]:
    """Yield every card (optionally restricted to one deck) as a `CardSummary`.

    The deck filter uses Anki's search syntax (`deck:"<name>"`) so it
    matches the deck plus all its sub-decks, which is what users
    typically expect.
    """
    query = f'deck:"{deck}"' if deck else ""
    for card_id in col.find_cards(query):
        yield _build_summary(col, int(card_id))


def find_struggling(
    col: Collection,
    *,
    min_lapses: int = 3,
    max_ease: int = 2000,
    deck: str | None = None,
) -> list[CardSummary]:
    """Heuristic: cards the user keeps getting wrong.

    A card qualifies if it has at least `min_lapses` historical lapses
    OR its current ease factor (Anki stores ease in permille — 2500 is
    the default "easy enough" baseline) is at or below `max_ease`. The
    OR is intentional: a low-ease card with zero lapses still indicates
    repeated trouble, just resolved before fully flunking.
    """
    out: list[CardSummary] = []
    for summary in iter_cards(col, deck=deck):
        if summary.lapses >= min_lapses or (
            summary.ease > 0 and summary.ease <= max_ease
        ):
            out.append(summary)
    return out


def add_tags_to_notes(
    col: Collection,
    note_ids: list[int],
    tags: list[str],
) -> None:
    """Add `tags` to every note in `note_ids` and persist.

    Uses `col.tags.bulk_add` which expects a space-separated tag string
    (Anki's canonical tag format). Modern Anki autosaves on every
    backend operation, but we still call `col.save()` defensively for
    callers running on older builds; the deprecation warning is benign.
    """
    if not note_ids or not tags:
        return
    from anki.notes import NoteId

    col.tags.bulk_add([NoteId(n) for n in note_ids], " ".join(tags))
    # Anki >= 23.x autosaves; save() is a deprecated no-op kept here so
    # behavior on older builds stays correct. Wrap to swallow the
    # DeprecationWarning-style error if/when it ever becomes a hard
    # failure.
    save = getattr(col, "save", None)
    if callable(save):
        try:
            save()
        except Exception:
            # Save is best-effort on modern Anki — backend already
            # committed the bulk_add op.
            pass
