"""PatternAnnotate transform: optional Anthropic-backed grammatical tagging."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from llama_index.core.schema import BaseNode, TransformComponent

PATTERN_MODEL = "claude-haiku-4-5-20251001"
MAX_TAGS = 5

_PROMPT = (
    "Analyze the Ukrainian sentence below and return ONLY a JSON array "
    "(no prose, no markdown fences) of up to {max_tags} short pattern tags "
    "describing its grammatical structure (e.g. cases, aspect, conjugation, "
    "verb tense). Tags must be lowercase snake_case strings such as "
    '"instrumental_case" or "verb_perfective".\n\nSentence: {text}'
)

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


class PatternAnnotate(TransformComponent):
    """Annotate ``metadata["patterns"]`` with grammatical pattern tags.

    The transform is a strict no-op when ``llm`` is ``None`` or when a
    node already carries ``metadata["patterns"]`` — making it idempotent
    for the LlamaIndex ``IngestionPipeline`` cache.

    The LLM client is duck-typed: anything exposing
    ``messages.create(model=..., max_tokens=..., messages=[...])`` and
    returning an object whose ``content[0].text`` is a JSON array works.
    """

    # ``TransformComponent`` is a pydantic ``BaseModel``; the class-level
    # annotations below become fields and pydantic synthesises ``__init__``.
    # ``model_config = arbitrary_types_allowed=True`` is inherited from the
    # parent so any LLM client object is accepted.
    llm: Any = None
    model: str = PATTERN_MODEL
    max_tags: int = MAX_TAGS

    @classmethod
    def class_name(cls) -> str:
        return "PatternAnnotate"

    def __call__(
        self, nodes: Sequence[BaseNode], **kwargs: Any
    ) -> Sequence[BaseNode]:
        if self.llm is None:
            return list(nodes)

        for node in nodes:
            if node.metadata.get("patterns"):
                continue
            tags = self._annotate(node.get_content())
            if tags:
                node.metadata["patterns"] = tags
        return list(nodes)

    def _annotate(self, text: str) -> list[str]:
        prompt = _PROMPT.format(max_tags=self.max_tags, text=text)
        response = self.llm.messages.create(
            model=self.model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = self._extract_text(response)
        return self._parse_tags(raw)

    @staticmethod
    def _extract_text(response: Any) -> str:
        # Anthropic SDK: response.content is a list of content blocks; the
        # first one has a ``.text`` attribute for text responses.
        try:
            block = response.content[0]
        except (AttributeError, IndexError, TypeError):
            return ""
        text = getattr(block, "text", None)
        if text is None and isinstance(block, dict):
            text = block.get("text", "")
        return text or ""

    def _parse_tags(self, raw: str) -> list[str]:
        if not raw:
            return []
        match = _JSON_ARRAY_RE.search(raw)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        tags = [str(item) for item in parsed if isinstance(item, str)]
        return tags[: self.max_tags]
