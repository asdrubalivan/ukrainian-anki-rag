"""Auto-detect the path to a user's `collection.anki2`.

Anki stores its data in a per-platform directory and supports multiple
profiles. Each profile is a subdirectory holding `collection.anki2` plus
media. The functions here find the right file without forcing the user
to configure anything for the common case, while still honoring explicit
overrides via `Config.anki_collection_path` and `Config.anki_profile`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Profile subdirectories that Anki creates but that are not user
# profiles. Detection skips these.
_RESERVED_PROFILE_DIRS: frozenset[str] = frozenset({"addons21", "crash.log"})


def default_anki_root() -> Path:
    """Return the platform-default Anki2 directory.

    No filesystem checks are performed here; callers should verify the
    returned path exists. This makes the function trivial to monkeypatch
    in tests.
    """
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Anki2"
    if sys.platform.startswith("win"):
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else home / "AppData" / "Roaming"
        return base / "Anki2"
    # Linux and other POSIX: follow XDG_DATA_HOME, fall back to ~/.local/share.
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else home / ".local" / "share"
    return base / "Anki2"


def list_profiles(root: Path) -> list[str]:
    """Return user profile directory names under `root`, sorted.

    Skips Anki's reserved/system directories and dotfiles. Returns an
    empty list when `root` does not exist; callers decide how to react.
    """
    if not root.exists() or not root.is_dir():
        return []
    profiles: list[str] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        if entry.name.startswith("."):
            continue
        if entry.name in _RESERVED_PROFILE_DIRS:
            continue
        profiles.append(entry.name)
    profiles.sort()
    return profiles


def detect_collection_path(
    profile: str | None = None,
    override: Path | None = None,
) -> Path:
    """Resolve the path to `collection.anki2`.

    Resolution order:
      1. `override` (full path) — used as-is if set; only existence is
         checked.
      2. `profile` — joined under `default_anki_root()`.
      3. First detected profile under `default_anki_root()`.

    Raises:
        FileNotFoundError: when no usable collection can be located.
            The message points at the most likely cause (Anki not run
            yet, wrong profile name, etc.) so the CLI can surface it
            verbatim.
    """
    if override is not None:
        path = Path(override).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"Anki collection override path does not exist: {path}"
            )
        return path

    root = default_anki_root()
    if not root.exists():
        raise FileNotFoundError(
            f"Anki data directory not found at {root}. "
            "Has Anki been launched at least once on this machine?"
        )

    if profile is not None:
        candidate = root / profile / "collection.anki2"
        if not candidate.exists():
            available = list_profiles(root)
            raise FileNotFoundError(
                f"No collection.anki2 for profile {profile!r} at {candidate}. "
                f"Available profiles: {available!r}"
            )
        return candidate

    profiles = list_profiles(root)
    if not profiles:
        raise FileNotFoundError(
            f"No Anki profiles found under {root}. "
            "Launch Anki once to create a profile."
        )
    candidate = root / profiles[0] / "collection.anki2"
    if not candidate.exists():
        raise FileNotFoundError(
            f"Profile directory {profiles[0]!r} exists but contains no "
            f"collection.anki2 (looked at {candidate})."
        )
    return candidate
