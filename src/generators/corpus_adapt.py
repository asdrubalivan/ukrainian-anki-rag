"""CorpusAdapt — adapt retrieved sentences (cards + Tatoeba) into new cards.

Used by VocabContextStrategy. The retriever returns up to fused_k nodes,
which we pass to Claude as exemplars. Claude rewrites them as fresh
Ukrainian/English Anki cards while avoiding duplicating existing cards.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from llama_index.core.schema import NodeWithScore

from src.needs import CardDraft, CardNeed


class _LLMClient(Protocol):
    messages: Any


PROMPT_TEMPLATE = """You generate Ukrainian Anki cards for a learner.

Topic / lemma: {query}

Below are existing exemplars (some are the user's current cards, others come from a corpus). Produce {n} NEW cards that:
- Use the topic in fresh, varied contexts.
- Don't duplicate the existing-card exemplars.
- Stay close to the corpus exemplars' style (natural Ukrainian).

Existing exemplars:
{exemplars}

Output exactly {n} cards as a JSON array. Each entry:
{{"front": "<Ukrainian sentence>", "back": "<English translation + one-line note>", "tags": ["<tag>"]}}
Output ONLY the JSON array."""


class CorpusAdapt:
    kind: str = "vocab"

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
        exemplars = _format_exemplars(retrieved)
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


def _format_exemplars(nodes: list[NodeWithScore]) -> str:
    lines: list[str] = []
    for n in nodes:
        text = (n.node.get_content() or "").replace("\n", " ").strip()
        if not text:
            continue
        ns = n.node.metadata.get("namespace") or (
            "cards" if "nid" in n.node.metadata else "corpus"
        )
        lines.append(f"- [{ns}] {text}")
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
