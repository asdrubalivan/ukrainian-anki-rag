"""OpenAIDirect — generate cards from scratch (no retrieval context).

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
    """Anything with `chat.completions.create(...)` — duck-types `openai.OpenAI`."""

    chat: Any


PROMPT_TEMPLATE = """You generate Ukrainian Anki cards for a learner.

Target: {query}

Produce exactly {n} cards. Output a JSON object with a single key "cards" whose value is an array. Each entry must be:
{{"front": "<Ukrainian prompt or sentence>", "back": "<English translation + brief grammar note>", "tags": ["<short_tag>", ...]}}

Constraints:
- Cards must directly exemplify the target.
- Front in Ukrainian; back in English with a one-line grammar note.
- 1-3 tags per card, snake_case, no spaces.
- Output ONLY valid JSON, no prose."""

_SYSTEM = (
    "You return only a JSON object with key 'cards' whose value is an array of card objects. "
    "No prose, no markdown."
)


class OpenAIDirect:
    kind: str = "grammar"

    def __init__(
        self,
        llm: _LLMClient | None,
        *,
        model: str = "gpt-4o-mini",
        max_tokens: int = 4096,
    ) -> None:
        self._llm = llm
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, need: CardNeed, retrieved: list[NodeWithScore]) -> list[CardDraft]:
        if self._llm is None:
            return []
        prompt = PROMPT_TEMPLATE.format(query=need.query, n=need.target_count)
        response = self._llm.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
        text = _extract_text(response)
        return _parse_drafts(text, source_kind=self.kind)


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


def _parse_drafts(text: str, *, source_kind: str) -> list[CardDraft]:
    if not text:
        return []
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if isinstance(data, dict):
        entries = data.get("cards")
    else:
        entries = data
    if not isinstance(entries, list):
        return []

    drafts: list[CardDraft] = []
    for entry in entries:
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
