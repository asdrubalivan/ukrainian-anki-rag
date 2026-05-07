"""PatternAnnotate transform: optional OpenAI-backed grammatical tagging."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from llama_index.core.schema import BaseNode, TransformComponent

PATTERN_MODEL = "gpt-4o-mini"
MAX_TAGS = 5

_PROMPT = (
    "Analyze the Ukrainian sentence below. Return a JSON object with key "
    '"patterns" whose value is an array of up to {max_tags} short pattern '
    "tags describing its grammatical structure (e.g. cases, aspect, "
    "conjugation, verb tense). Tags must be lowercase snake_case such as "
    '"instrumental_case" or "verb_perfective".\n\nSentence: {text}'
)

_SYSTEM = (
    "You return only a JSON object with key 'patterns' whose value is an array "
    "of lowercase snake_case grammatical tag strings. No prose, no markdown."
)

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


class PatternAnnotate(TransformComponent):
    """Annotate ``metadata["patterns"]`` with grammatical pattern tags.

    The transform is a strict no-op when ``llm`` is ``None`` or when a
    node already carries ``metadata["patterns"]`` — making it idempotent
    for the LlamaIndex ``IngestionPipeline`` cache.

    The LLM client is duck-typed: anything exposing
    ``chat.completions.create(model=..., messages=[...])`` and returning
    an object with ``choices[0].message.content`` works (i.e. the
    `openai.OpenAI` shape).
    """

    # ``TransformComponent`` is a pydantic ``BaseModel``; the class-level
    # annotations below become fields and pydantic synthesises ``__init__``.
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
        response = self.llm.chat.completions.create(
            model=self.model,
            max_tokens=256,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
        raw = self._extract_text(response)
        return self._parse_tags(raw)

    @staticmethod
    def _extract_text(response: Any) -> str:
        try:
            choice = response.choices[0]
        except (AttributeError, IndexError, TypeError):
            return ""
        msg = getattr(choice, "message", None)
        if msg is None and isinstance(choice, dict):
            msg = choice.get("message")
        content = getattr(msg, "content", None)
        if content is None and isinstance(msg, dict):
            content = msg.get("content")
        return content or ""

    def _parse_tags(self, raw: str) -> list[str]:
        if not raw:
            return []
        # Primary path: response_format=json_object returns a top-level object.
        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError:
            match = _JSON_ARRAY_RE.search(raw)
            if not match:
                return []
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []

        if isinstance(parsed, dict):
            parsed = parsed.get("patterns", [])
        if not isinstance(parsed, list):
            return []
        tags = [str(item) for item in parsed if isinstance(item, str)]
        return tags[: self.max_tags]
