"""GeneratorsProvider — wires the Generator implementations.

The default LLM client comes from `anthropic_client`. If `ANTHROPIC_API_KEY`
is not set in `Config`, the provider returns None and all generators become
strict no-ops (useful for indexing-only flows and tests).
"""

from __future__ import annotations

from typing import Any

from dishka import Provider, Scope, provide

from src.config import Config
from src.generators.base import Generator
from src.generators.claude_direct import ClaudeDirect
from src.generators.corpus_adapt import CorpusAdapt
from src.generators.pattern_modeled import PatternModeled


class GeneratorsProvider(Provider):
    @provide(scope=Scope.APP)
    def anthropic_client(self, cfg: Config) -> Any:
        if not cfg.anthropic_api_key:
            return None
        # Lazy import: anthropic is only needed when a generator actually fires.
        from anthropic import Anthropic

        return Anthropic(api_key=cfg.anthropic_api_key)

    @provide(scope=Scope.REQUEST)
    def claude_direct(self, llm: Any, cfg: Config) -> ClaudeDirect:
        return ClaudeDirect(llm, model=cfg.llm_model, max_tokens=cfg.llm_max_tokens)

    @provide(scope=Scope.REQUEST)
    def corpus_adapt(self, llm: Any, cfg: Config) -> CorpusAdapt:
        return CorpusAdapt(llm, model=cfg.llm_model, max_tokens=cfg.llm_max_tokens)

    @provide(scope=Scope.REQUEST)
    def pattern_modeled(self, llm: Any, cfg: Config) -> PatternModeled:
        return PatternModeled(llm, model=cfg.llm_model, max_tokens=cfg.llm_max_tokens)

    @provide(scope=Scope.REQUEST)
    def by_kind(
        self,
        claude_direct: ClaudeDirect,
        corpus_adapt: CorpusAdapt,
        pattern_modeled: PatternModeled,
    ) -> dict[str, Generator]:
        return {g.kind: g for g in (claude_direct, corpus_adapt, pattern_modeled)}
