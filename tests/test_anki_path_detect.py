"""Tests for `src.anki.path_detect`.

These tests stay platform-agnostic by monkeypatching `Path.home` and the
`sys.platform` value, so the same suite covers macOS, Linux, and
Windows resolution rules without touching the real filesystem.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.anki import path_detect


def _make_profile(root: Path, name: str) -> Path:
    profile_dir = root / name
    profile_dir.mkdir(parents=True)
    collection = profile_dir / "collection.anki2"
    collection.write_bytes(b"fake")
    return collection


class TestDefaultAnkiRoot:
    def test_macos(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(path_detect, "sys", _StubSys("darwin"))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        root = path_detect.default_anki_root()
        assert root == tmp_path / "Library" / "Application Support" / "Anki2"

    def test_linux_default(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(path_detect, "sys", _StubSys("linux"))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        root = path_detect.default_anki_root()
        assert root == tmp_path / ".local" / "share" / "Anki2"

    def test_linux_with_xdg(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(path_detect, "sys", _StubSys("linux"))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
        root = path_detect.default_anki_root()
        assert root == tmp_path / "xdg" / "Anki2"

    def test_windows(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(path_detect, "sys", _StubSys("win32"))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
        root = path_detect.default_anki_root()
        assert root == tmp_path / "AppData" / "Roaming" / "Anki2"

    def test_windows_no_appdata(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(path_detect, "sys", _StubSys("win32"))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.delenv("APPDATA", raising=False)
        root = path_detect.default_anki_root()
        assert root == tmp_path / "AppData" / "Roaming" / "Anki2"


class TestListProfiles:
    def test_returns_sorted_user_profiles(self, tmp_path: Path) -> None:
        (tmp_path / "User 1").mkdir()
        (tmp_path / "Alice").mkdir()
        (tmp_path / "addons21").mkdir()  # reserved
        (tmp_path / ".DS_Store").mkdir()  # dotfile
        (tmp_path / "stray.txt").write_text("ignore me")
        assert path_detect.list_profiles(tmp_path) == ["Alice", "User 1"]

    def test_missing_root_returns_empty(self, tmp_path: Path) -> None:
        assert path_detect.list_profiles(tmp_path / "nope") == []

    def test_root_is_file_returns_empty(self, tmp_path: Path) -> None:
        f = tmp_path / "file"
        f.write_text("x")
        assert path_detect.list_profiles(f) == []


class TestDetectCollectionPath:
    def test_override_used_verbatim(self, tmp_path: Path) -> None:
        target = tmp_path / "custom.anki2"
        target.write_bytes(b"x")
        assert path_detect.detect_collection_path(override=target) == target

    def test_override_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="override path does not exist"):
            path_detect.detect_collection_path(override=tmp_path / "missing.anki2")

    def test_named_profile(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "Anki2"
        _make_profile(root, "User 1")
        monkeypatch.setattr(path_detect, "default_anki_root", lambda: root)
        result = path_detect.detect_collection_path(profile="User 1")
        assert result == root / "User 1" / "collection.anki2"

    def test_named_profile_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "Anki2"
        _make_profile(root, "Alice")
        monkeypatch.setattr(path_detect, "default_anki_root", lambda: root)
        with pytest.raises(FileNotFoundError, match="Available profiles.*Alice"):
            path_detect.detect_collection_path(profile="Bob")

    def test_first_profile_when_unspecified(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "Anki2"
        _make_profile(root, "Zeta")
        _make_profile(root, "Alpha")
        monkeypatch.setattr(path_detect, "default_anki_root", lambda: root)
        result = path_detect.detect_collection_path()
        # list_profiles sorts; "Alpha" should come first.
        assert result == root / "Alpha" / "collection.anki2"

    def test_no_anki_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            path_detect, "default_anki_root", lambda: tmp_path / "Anki2"
        )
        with pytest.raises(FileNotFoundError, match="Has Anki been launched"):
            path_detect.detect_collection_path()

    def test_no_profiles(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "Anki2"
        root.mkdir()
        monkeypatch.setattr(path_detect, "default_anki_root", lambda: root)
        with pytest.raises(FileNotFoundError, match="No Anki profiles found"):
            path_detect.detect_collection_path()

    def test_profile_dir_without_collection(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "Anki2"
        (root / "Empty").mkdir(parents=True)
        monkeypatch.setattr(path_detect, "default_anki_root", lambda: root)
        with pytest.raises(FileNotFoundError, match="contains no.*collection.anki2"):
            path_detect.detect_collection_path()


class _StubSys:
    """Minimal stand-in for the `sys` module used by `path_detect`."""

    def __init__(self, platform: str) -> None:
        self.platform = platform


# Sanity check: ensure os module is still importable in tests (caught
# regressions where stubs leak between tests).
def test_os_intact() -> None:
    assert os.path.sep in ("/", "\\")
