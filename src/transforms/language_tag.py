"""LanguageTag transform: tags Cyrillic-bearing nodes as ``uk`` and drops the rest."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from llama_index.core.schema import BaseNode, TransformComponent

_CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")


class LanguageTag(TransformComponent):
    """Annotate ``metadata["lang"]`` and filter out non-Ukrainian junk.

    Heuristic: if the text contains any Cyrillic codepoint, the node is
    tagged ``"uk"`` and kept. Otherwise it is tagged ``"other"`` and
    removed from the returned list. Pre-existing ``lang`` values are
    respected and never overwritten; nodes already tagged ``"other"`` are
    likewise dropped.
    """

    @classmethod
    def class_name(cls) -> str:
        return "LanguageTag"

    def __call__(
        self, nodes: Sequence[BaseNode], **kwargs: Any
    ) -> Sequence[BaseNode]:
        kept: list[BaseNode] = []
        for node in nodes:
            lang = node.metadata.get("lang") if node.metadata else None
            if lang is None:
                lang = self._detect(node.get_content())
                node.metadata["lang"] = lang
            if lang == "other":
                continue
            kept.append(node)
        return kept

    @staticmethod
    def _detect(text: str) -> str:
        return "uk" if _CYRILLIC_RE.search(text) else "other"
