"""OpenAIPatternModeled — generate prerequisite cards modeled on struggling cards.

Used by PrerequisiteStrategy. The retriever returns cards the user is
currently struggling with (high lapses or low ease). OpenAI generates
simpler prerequisite cards that build the foundation those struggling
cards depend on.
"""

from __future__ import annotations

from typing import Any, Protocol

from llama_index.core.schema import NodeWithScore

from src.generators.openai_direct import _extract_text, _parse_drafts
from src.needs import CardDraft, CardNeed


class _LLMClient(Protocol):
    chat: Any


PROMPT_TEMPLATE = """You generate Ukrainian Anki *prerequisite* cards for a learner.

The user is struggling with these cards:
{exemplars}

Topic context: {query}

Diagnose 1-2 likely prerequisites the learner is missing (e.g. case ending, common verb pattern, lexical gap), and produce {n} simpler cards that drill those prerequisites. Each prerequisite card should be solvable in seconds.

Output a JSON object with a single key "cards" whose value is an array of exactly {n} entries:
{{"front": "<Ukrainian>", "back": "<English + grammar note>", "tags": ["prereq", "<topic>"]}}
Output ONLY valid JSON."""

_SYSTEM = (
    "You return only a JSON object with key 'cards' whose value is an array of card objects. "
    "No prose, no markdown."
)


class OpenAIPatternModeled:
    kind: str = "prereq"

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
        if self._llm is None or not retrieved:
            return []
        exemplars = _format_struggling(retrieved)
        prompt = PROMPT_TEMPLATE.format(
            query=need.query,
            n=need.target_count,
            exemplars=exemplars,
        )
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


def _format_struggling(nodes: list[NodeWithScore]) -> str:
    lines: list[str] = []
    for n in nodes:
        md = n.node.metadata
        text = (n.node.get_content() or "").replace("\n", " ").strip()
        lapses = md.get("lapses", "?")
        ease = md.get("ease", "?")
        lines.append(f"- (lapses={lapses}, ease={ease}) {text}")
    return "\n".join(lines) if lines else "(none)"
