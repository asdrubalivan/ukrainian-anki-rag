"""Tests for `src.providers.anki.AnkiProvider`.

Wiring shape only — we don't open a real collection here. The point is
to prove that overriding `AnkiProvider`'s methods (the documented
testing pattern in `ARCHITECTURE.md`) yields the expected `Path` and
`Collection` instances, and that `Config` flows through.
"""

from pathlib import Path

import pytest
from anki.collection import Collection
from dishka import Provider, Scope, make_container, provide
from pytest_mock import MockerFixture

from src.config import Config
from src.providers.anki import AnkiProvider


class _FakeCollection:
    """Stand-in for `anki.collection.Collection` — only `close()` is called."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _ConfigProvider(Provider):
    """Minimal Config provider used by every test in this file."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self._cfg = cfg

    @provide(scope=Scope.APP)
    def cfg(self) -> Config:
        return self._cfg


class _MockAnkiProvider(AnkiProvider):
    """Override both methods to point at a controllable in-memory state."""

    def __init__(self, path: Path, col: object) -> None:
        super().__init__()
        self._path = path
        self._col = col

    @provide(scope=Scope.APP)
    def collection_path(self, cfg: Config) -> Path:  # type: ignore[override]
        return self._path

    @provide(scope=Scope.APP)
    def collection(self, path: Path) -> Collection:  # type: ignore[override]
        # The test-side override returns the canned object directly. We
        # keep the `path` parameter so dishka still traces the
        # dependency edge.
        assert path == self._path
        return self._col  # type: ignore[return-value]


def test_path_and_collection_resolve(tmp_path: Path) -> None:
    fake = _FakeCollection()
    target = tmp_path / "stub.anki2"
    target.write_bytes(b"x")

    container = make_container(
        _ConfigProvider(Config()),
        _MockAnkiProvider(target, fake),
    )
    try:
        assert container.get(Path) == target
        assert container.get(Collection) is fake
    finally:
        container.close()


def test_real_provider_uses_config_override(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    """The non-mocked `AnkiProvider.collection_path` honors Config overrides."""
    fake_path = tmp_path / "explicit.anki2"
    fake_path.write_bytes(b"x")

    fake = _FakeCollection()
    open_mock = mocker.patch("src.providers.anki.open_collection", return_value=fake)

    cfg = Config(anki_collection_path=fake_path, anki_profile=None)
    container = make_container(_ConfigProvider(cfg), AnkiProvider())
    try:
        resolved_path = container.get(Path)
        assert resolved_path == fake_path

        col = container.get(Collection)
        assert col is fake
        open_mock.assert_called_once_with(fake_path)
    finally:
        container.close()
    # The generator-style provider should have closed the collection.
    assert fake.closed is True


def test_real_provider_raises_when_no_anki(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    """Auto-detection failure surfaces as FileNotFoundError, not a silent miss."""
    mocker.patch(
        "src.providers.anki.detect_collection_path",
        side_effect=FileNotFoundError("nope"),
    )
    cfg = Config()
    container = make_container(_ConfigProvider(cfg), AnkiProvider())
    try:
        with pytest.raises(FileNotFoundError, match="nope"):
            container.get(Path)
    finally:
        container.close()
