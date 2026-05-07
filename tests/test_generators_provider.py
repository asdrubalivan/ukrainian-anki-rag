"""Smoke wiring for GeneratorsProvider — verify no-op when no API key."""

from __future__ import annotations

from pathlib import Path

from dishka import Provider, Scope, make_container, provide

from src.config import Config
from src.generators.base import Generator
from src.providers.generators import GeneratorsProvider


class _NoKeyConfigProvider(Provider):
    """Override Config so anthropic_api_key is unset."""

    def __init__(self, data_dir: Path) -> None:
        super().__init__()
        self._data_dir = data_dir

    @provide(scope=Scope.APP)
    def config(self) -> Config:
        return Config(
            anthropic_api_key=None,
            data_dir=self._data_dir,
        )


def test_generators_by_kind_has_all_three(tmp_path: Path) -> None:
    container = make_container(
        _NoKeyConfigProvider(tmp_path),
        GeneratorsProvider(),
    )
    with container() as ctx:
        by_kind = ctx.get(dict[str, Generator])
    assert set(by_kind.keys()) == {"grammar", "vocab", "prereq"}
    container.close()


def test_generators_are_noops_without_api_key(tmp_path: Path) -> None:
    container = make_container(
        _NoKeyConfigProvider(tmp_path),
        GeneratorsProvider(),
    )
    from src.needs import CardNeed

    with container() as ctx:
        by_kind = ctx.get(dict[str, Generator])
        result = by_kind["grammar"].generate(
            CardNeed(kind="grammar", query="instrumental"),
            retrieved=[],
        )
    assert result == []
    container.close()
