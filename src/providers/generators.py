"""GeneratorsProvider — wires the Generator implementations.

The default LLM client comes from `openai_client`. If `OPENAI_API_KEY`
is not set in `Config`, the provider returns None and all generators
become strict no-ops (useful for tests and indexing-only flows).
"""

from __future__ import annotations

from typing import Any

from dishka import Provider, Scope, provide

from src.config import Config
from src.generators.base import Generator
from src.generators.openai_corpus_adapt import OpenAICorpusAdapt
from src.generators.openai_direct import OpenAIDirect
from src.generators.openai_pattern_modeled import OpenAIPatternModeled


class GeneratorsProvider(Provider):
    @provide(scope=Scope.APP)
    def openai_client(self, cfg: Config) -> Any:
        if not cfg.openai_api_key:
            return None
        # Lazy import: openai is only needed when a generator actually fires.
        from openai import OpenAI

        return OpenAI(api_key=cfg.openai_api_key)

    @provide(scope=Scope.REQUEST)
    def openai_direct(self, llm: Any, cfg: Config) -> OpenAIDirect:
        return OpenAIDirect(llm, model=cfg.llm_model, max_tokens=cfg.llm_max_tokens)

    @provide(scope=Scope.REQUEST)
    def openai_corpus_adapt(self, llm: Any, cfg: Config) -> OpenAICorpusAdapt:
        return OpenAICorpusAdapt(llm, model=cfg.llm_model, max_tokens=cfg.llm_max_tokens)

    @provide(scope=Scope.REQUEST)
    def openai_pattern_modeled(self, llm: Any, cfg: Config) -> OpenAIPatternModeled:
        return OpenAIPatternModeled(llm, model=cfg.llm_model, max_tokens=cfg.llm_max_tokens)

    @provide(scope=Scope.REQUEST)
    def by_kind(
        self,
        direct: OpenAIDirect,
        corpus_adapt: OpenAICorpusAdapt,
        pattern_modeled: OpenAIPatternModeled,
    ) -> dict[str, Generator]:
        return {g.kind: g for g in (direct, corpus_adapt, pattern_modeled)}
