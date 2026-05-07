"""Container composition.

`build_container()` returns the application container with every Provider
wired in. Tests build their own container with mock providers replacing
the production ones.
"""

from __future__ import annotations

from dishka import AsyncContainer, Container, Provider, Scope, make_container, provide

from src.config import Config
from src.providers.anki import AnkiProvider
from src.providers.generators import GeneratorsProvider
from src.providers.index import IndexProvider
from src.providers.pipeline import PipelineProvider
from src.providers.sources import SourcesProvider
from src.providers.strategies import StrategiesProvider
from src.providers.transforms import TransformsProvider


class ConfigProvider(Provider):
    """Loads `Config` from environment + .env once per container."""

    @provide(scope=Scope.APP)
    def config(self) -> Config:
        return Config()


def build_container(*overrides: Provider) -> Container:
    """Compose the production container.

    Pass extra Providers in `overrides` to add or replace bindings (dishka
    resolves to the LAST registered provider for any given type, so an
    override-style provider must come AFTER the base providers).
    """
    return make_container(
        ConfigProvider(),
        AnkiProvider(),
        SourcesProvider(),
        TransformsProvider(),
        IndexProvider(),
        PipelineProvider(),
        StrategiesProvider(),
        GeneratorsProvider(),
        *overrides,
    )


__all__ = ["build_container", "Container", "AsyncContainer", "Scope"]
