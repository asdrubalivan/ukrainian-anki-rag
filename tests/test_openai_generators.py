"""Direct tests for OpenAI generators with a mocked OpenAI client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from llama_index.core.schema import NodeWithScore, TextNode

from src.generators.openai_corpus_adapt import OpenAICorpusAdapt
from src.generators.openai_direct import OpenAIDirect, _parse_drafts
from src.generators.openai_pattern_modeled import OpenAIPatternModeled
from src.needs import CardNeed


class _FakeCompletions:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.payload))]
        )


class _FakeClient:
    def __init__(self, payload: str) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payload))


_PAYLOAD = (
    '{"cards": ['
    '{"front": "Я читаю книгу", "back": "I read a book.", "tags": ["accusative"]},'
    '{"front": "Ми говоримо", "back": "We speak.", "tags": ["verb"]}'
    "]}"
)


def _node(text: str, **md: Any) -> NodeWithScore:
    return NodeWithScore(node=TextNode(text=text, metadata=md), score=1.0)


def test_openai_direct_generates_drafts_from_json_object() -> None:
    client = _FakeClient(_PAYLOAD)
    gen = OpenAIDirect(client, model="gpt-4o-mini")
    need = CardNeed(kind="grammar", query="instrumental case", target_count=2)
    drafts = gen.generate(need, retrieved=[])
    assert len(drafts) == 2
    assert drafts[0].front == "Я читаю книгу"
    assert drafts[0].source_kind == "grammar"
    call = client.chat.completions.calls[0]
    assert call["model"] == "gpt-4o-mini"
    assert call["response_format"] == {"type": "json_object"}


def test_openai_direct_no_op_without_client() -> None:
    gen = OpenAIDirect(None)
    drafts = gen.generate(CardNeed(kind="grammar", query="x"), retrieved=[])
    assert drafts == []


def test_openai_corpus_adapt_requires_retrieved_nodes() -> None:
    client = _FakeClient(_PAYLOAD)
    gen = OpenAICorpusAdapt(client)
    drafts = gen.generate(CardNeed(kind="vocab", query="бути"), retrieved=[])
    assert drafts == []
    assert client.chat.completions.calls == []


def test_openai_corpus_adapt_uses_exemplars() -> None:
    client = _FakeClient(_PAYLOAD)
    gen = OpenAICorpusAdapt(client, model="gpt-4o-mini")
    nodes = [_node("Він іде додому.", namespace="corpus")]
    drafts = gen.generate(
        CardNeed(kind="vocab", query="іти", target_count=2),
        retrieved=nodes,
    )
    assert len(drafts) == 2
    user_msg = client.chat.completions.calls[0]["messages"][-1]["content"]
    assert "[corpus] Він іде додому." in user_msg


def test_openai_pattern_modeled_includes_struggle_metadata() -> None:
    client = _FakeClient(_PAYLOAD)
    gen = OpenAIPatternModeled(client)
    nodes = [_node("Я не розумію.", lapses=4, ease=1800)]
    drafts = gen.generate(
        CardNeed(kind="prereq", query="negation", target_count=2),
        retrieved=nodes,
    )
    assert len(drafts) == 2
    user_msg = client.chat.completions.calls[0]["messages"][-1]["content"]
    assert "lapses=4" in user_msg
    assert "ease=1800" in user_msg


def test_parse_drafts_falls_back_to_top_level_array() -> None:
    """Models that ignore json_object wrapper and return a bare array should still parse."""
    bare = '[{"front": "a", "back": "b", "tags": ["x"]}]'
    drafts = _parse_drafts(bare, source_kind="grammar")
    assert len(drafts) == 1
    assert drafts[0].tags == ["x"]


def test_parse_drafts_skips_invalid_entries() -> None:
    payload = (
        '{"cards": ['
        '{"front": "ok", "back": "ok"},'
        '{"front": "", "back": "no front"},'
        '"not-a-dict"'
        "]}"
    )
    drafts = _parse_drafts(payload, source_kind="grammar")
    assert len(drafts) == 1
