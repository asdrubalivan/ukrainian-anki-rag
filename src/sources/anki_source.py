"""AnkiCollectionSource — yields one Document per Anki note.

This is a Source implementation for the SourcesProvider. It deliberately
duck-types on the `anki.collection.Collection` API so it does not pull in
`src/anki/access.py` (which lives on a parallel feature branch).

One Document per *note* (not per card): multiple cards from the same note
share the same fields, so we collapse them. Card-level stats (lapses,
ease, interval, deck) are aggregated across the note's cards by picking
the *worst* card (max lapses, min ease, min interval) — the heuristic
later strategies use to surface "struggle" cards. The deck is taken from
the first card.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from llama_index.core.schema import Document

if TYPE_CHECKING:
    from anki.collection import Collection


FIELD_SEPARATOR = "\n---\n"


class AnkiCollectionSource:
    """Source: yields a Document per note in an Anki Collection."""

    namespace: str = "cards"

    def __init__(self, col: Collection) -> None:
        self._col = col

    def load(self) -> Iterable[Document]:
        col = self._col
        for nid in col.find_notes(""):
            note = col.get_note(nid)
            cards = [col.get_card(cid) for cid in note.card_ids()]

            if cards:
                # Worst-card heuristic: highest lapses, lowest ease/interval.
                lapses = max(c.lapses for c in cards)
                # `factor` is 0 for new cards; treat that as "no data".
                eases = [c.factor for c in cards if c.factor > 0]
                ease = min(eases) if eases else 0
                intervals = [c.ivl for c in cards if c.ivl > 0]
                interval = min(intervals) if intervals else 0
                deck = col.decks.name(cards[0].did)
            else:
                lapses = 0
                ease = 0
                interval = 0
                deck = ""

            text = FIELD_SEPARATOR.join(f for f in note.fields if f)
            metadata: dict[str, object] = {
                "nid": int(note.id),
                "tags": list(note.tags),
                "lapses": int(lapses),
                "ease": int(ease),
                "deck": str(deck),
                "interval": int(interval),
            }
            yield Document(text=text, metadata=metadata)
