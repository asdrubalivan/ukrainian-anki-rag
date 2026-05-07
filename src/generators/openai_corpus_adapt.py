"""OpenAICorpusAdapt — adapt retrieved sentences (cards + Tatoeba) into new cards.

Used by VocabContextStrategy. The retriever returns up to fused_k nodes,
which we pass to OpenAI as exemplars. The model rewrites them as fresh
Ukrainian/English Anki cards while avoiding duplicating existing cards.
"""

from __future__ import annotations

from typing import Any, Protocol

from llama_index.core.schema import NodeWithScore

from src.generators.openai_direct import _extract_text, _parse_drafts
from src.needs import CardDraft, CardNeed


class _LLMClient(Protocol):
    chat: Any


PROMPT_TEMPLATE = """You generate Ukrainian Anki cards for a learner.

Topic / lemma: {query}

Below are existing exemplars (some are the user's current cards, others come from a corpus). Produce {n} NEW cards that:
- Use the topic in fresh, varied contexts.
- Don't duplicate the existing-card exemplars.
- Stay close to the corpus exemplars' style (natural Ukrainian).

Existing exemplars:
{exemplars}

Output a JSON object with a single key "cards" whose value is an array of exactly {n} entries:
{{"front": "<Ukrainian sentence>", "back": "<English translation + one-line note>", "tags": ["<tag>"]}}
Output ONLY valid JSON."""

_SYSTEM = (
    "You return only a JSON object with key 'cards' whose value is an array of card objects. "
    "No prose, no markdown."
)


class OpenAICorpusAdapt:
    kind: str = "vocab"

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
        exemplars = _format_exemplars(retrieved)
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
