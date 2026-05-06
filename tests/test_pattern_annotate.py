"""Tests for PatternAnnotate (mocked Anthropic client)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from llama_index.core.schema import Document

from src.transforms.pattern_annotate import PatternAnnotate


class _FakeMessages:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(text=self.payload)]
        )


class _FakeClient:
    def __init__(self, payload: str) -> None:
        self.messages = _FakeMessages(payload)


def test_noop_when_client_is_none() -> None:
    transform = PatternAnnotate(llm=None)
    doc = Document(text="Я читаю книгу.", metadata={})
    out = transform([doc])
    assert "patterns" not in out[0].metadata


def test_annotates_with_parsed_patterns() -> None:
    client = _FakeClient('["accusative_case", "verb_imperfective"]')
    transform = PatternAnnotate(llm=client)
    doc = Document(text="Я читаю книгу.", metadata={})
    out = transform([doc])
    assert out[0].metadata["patterns"] == [
        "accusative_case",
        "verb_imperfective",
    ]
    # Used the configured haiku model.
    assert client.messages.calls[0]["model"].startswith("claude-haiku")


def test_caps_at_five_tags() -> None:
    payload = '["a","b","c","d","e","f","g"]'
    client = _FakeClient(payload)
    transform = PatternAnnotate(llm=client)
    doc = Document(text="Привіт", metadata={})
    out = transform([doc])
    assert out[0].metadata["patterns"] == ["a", "b", "c", "d", "e"]


def test_skips_nodes_with_existing_patterns() -> None:
    client = _FakeClient('["should_not_be_used"]')
    transform = PatternAnnotate(llm=client)
    doc = Document(
        text="Привіт", metadata={"patterns": ["preserved_tag"]}
    )
    out = transform([doc])
    assert out[0].metadata["patterns"] == ["preserved_tag"]
    assert client.messages.calls == []  # no LLM call


def test_handles_extra_prose_around_json_array() -> None:
    payload = "Sure! Here are the tags:\n[\"nominative_case\"]\nDone."
    client = _FakeClient(payload)
    transform = PatternAnnotate(llm=client)
    doc = Document(text="Привіт", metadata={})
    out = transform([doc])
    assert out[0].metadata["patterns"] == ["nominative_case"]


def test_handles_unparseable_response_gracefully() -> None:
    client = _FakeClient("totally not json")
    transform = PatternAnnotate(llm=client)
    doc = Document(text="Привіт", metadata={})
    out = transform([doc])
    assert "patterns" not in out[0].metadata
