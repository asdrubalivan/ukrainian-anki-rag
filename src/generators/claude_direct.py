"""ClaudeDirect — Claude generates cards from scratch (no retrieval context).

Used by GrammarTargetStrategy. The LLM has stronger priors on grammar
patterns than your card collection does, so the prompt explains the
grammatical target and asks for N card drafts in a strict JSON format.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from llama_index.core.schema import NodeWithScore

from src.needs import CardDraft, CardNeed


class _LLMClient(Protocol):
    """Anything with `messages.create(...)` — duck-types `anthropic.Anthropic`."""

    messages: Any


PROMPT_TEMPLATE = """You generate Ukrainian Anki cards for a learner.

Target: {query}

Produce exactly {n} cards as a JSON array. Each entry must be:
{{"front": "<Ukrainian prompt or sentence>", "back": "<English translation + brief grammar note>", "tags": ["<short_tag>", ...]}}

Constraints:
- Cards must directly exemplify the target.
- Front in Ukrainian; back in English with a one-line grammar note.
- 1-3 tags per card, snake_case, no spaces.
- Output ONLY the JSON array, no prose."""


class ClaudeDirect:
    kind: str = "grammar"

    def __init__(
        self,
        llm: _LLMClient | None,
        *,
        model: str = "claude-opus-4-7",
        max_tokens: int = 4096,
    ) -> None:
        self._llm = llm
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, need: CardNeed, retrieved: list[NodeWithScore]) -> list[CardDraft]:
        if self._llm is None:
            return []
        prompt = PROMPT_TEMPLATE.format(query=need.query, n=need.target_count)
        response = self._llm.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = _extract_text(response)
        return _parse_drafts(text, source_kind=self.kind)


def _extract_text(response: Any) -> str:
    blocks = getattr(response, "content", []) or []
    parts: list[str] = []
    for b in blocks:
        text = getattr(b, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def _parse_drafts(text: str, *, source_kind: str) -> list[CardDraft]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    drafts: list[CardDraft] = []
    if not isinstance(data, list):
        return []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        front = str(entry.get("front", "")).strip()
        back = str(entry.get("back", "")).strip()
        if not front or not back:
            continue
        raw_tags = entry.get("tags", [])
        tags = [str(t) for t in raw_tags if isinstance(t, str)]
        drafts.append(CardDraft(front=front, back=back, tags=tags, source_kind=source_kind))
    return drafts
