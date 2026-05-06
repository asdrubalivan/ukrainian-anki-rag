"""Anki access layer: path detection and a typed wrapper over `anki.collection`."""

from src.anki.access import (
    CardSummary,
    add_tags_to_notes,
    find_struggling,
    iter_cards,
    open_collection,
)
from src.anki.path_detect import (
    default_anki_root,
    detect_collection_path,
    list_profiles,
)

__all__ = [
    "CardSummary",
    "add_tags_to_notes",
    "default_anki_root",
    "detect_collection_path",
    "find_struggling",
    "iter_cards",
    "list_profiles",
    "open_collection",
]
