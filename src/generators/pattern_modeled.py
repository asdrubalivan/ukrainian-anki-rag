"""PatternModeled — generate prerequisite cards modeled on struggling cards.

Used by PrerequisiteStrategy. The retriever returns cards the user is
currently struggling with (high lapses or low ease). Claude generates
simpler prerequisite cards that build the foundation those struggling
cards depend on.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from llama_index.core.schema import NodeWithScore

from src.needs import CardDraft, CardNeed


class _LLMClient(Protocol):
    messages: Any


PROMPT_TEMPLATE = """You generate Ukrainian Anki *prerequisite* cards for a learner.

The user is struggling with these cards:
{exemplars}

Topic context: {query}

Diagnose 1-2 likely prerequisites the learner is missing (e.g. case ending, common verb pattern, lexical gap), and produce {n} simpler cards that drill those prerequisites. Each prerequisite card should be solvable in seconds.

Output exactly {n} cards as a JSON array:
{{"front": "<Ukrainian>", "back": "<English + grammar note>", "tags": ["prereq", "<topic>"]}}
Output ONLY the JSON array."""


class PatternModeled:
    kind: str = "prereq"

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
        if self._llm is None or not retrieved:
            return []
        exemplars = _format_struggling(retrieved)
        prompt = PROMPT_TEMPLATE.format(
            query=need.query,
            n=need.target_count,
            exemplars=exemplars,
        )
        response = self._llm.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = _extract_text(response)
        return _parse_drafts(text, source_kind=self.kind)


def _format_struggling(nodes: list[NodeWithScore]) -> str:
    lines: list[str] = []
    for n in nodes:
        md = n.node.metadata
        text = (n.node.get_content() or "").replace("\n", " ").strip()
        lapses = md.get("lapses", "?")
        ease = md.get("ease", "?")
        lines.append(f"- (lapses={lapses}, ease={ease}) {text}")
    return "\n".join(lines) if lines else "(none)"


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
    if not isinstance(data, list):
        return []
    drafts: list[CardDraft] = []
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
