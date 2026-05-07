"""AnkiHtmlClean transform: strips HTML, sound/image refs from Anki card nodes."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from bs4 import BeautifulSoup
from llama_index.core.schema import BaseNode, TransformComponent

_SOUND_RE = re.compile(r"\[sound:[^\]]*\]", re.IGNORECASE)
_IMG_REF_RE = re.compile(r"\[img:[^\]]*\]", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


class AnkiHtmlClean(TransformComponent):
    """Clean Anki-flavoured HTML/markup from card nodes.

    Applied only to nodes whose ``metadata["namespace"]`` is ``"cards"`` or
    that carry an ``nid`` metadata key (set by ``AnkiCollectionSource``).
    Other nodes pass through untouched so that corpus content is never
    mutated.
    """

    @classmethod
    def class_name(cls) -> str:
        # Distinct class_name → distinct IngestionCache key. Without this
        # override every TransformComponent hashes identically and a
        # downstream transform sees the cached output of an upstream one.
        return "AnkiHtmlClean"

    def __call__(
        self, nodes: Sequence[BaseNode], **kwargs: Any
    ) -> Sequence[BaseNode]:
        for node in nodes:
            if not self._applies(node):
                continue
            text = node.get_content()
            cleaned = self._clean(text)
            node.set_content(cleaned)
        return list(nodes)

    @staticmethod
    def _applies(node: BaseNode) -> bool:
        meta = node.metadata or {}
        return meta.get("namespace") == "cards" or "nid" in meta

    @staticmethod
    def _clean(text: str) -> str:
        # 1. HTML -> plain text (handles <b>, <img>, <br>, etc.)
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
        # 2. Drop Anki sound + bracketed image references.
        text = _SOUND_RE.sub(" ", text)
        text = _IMG_REF_RE.sub(" ", text)
        # 3. Collapse whitespace.
        text = _WHITESPACE_RE.sub(" ", text).strip()
        return text
