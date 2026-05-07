"""Smoke tests for the CLI scripts — argparse + cost guard logic only."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = REPO_ROOT / ".venv" / "bin" / "python"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(PYTHON), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_build_index_help_runs() -> None:
    result = _run("scripts/build_index.py", "--help")
    assert result.returncode == 0
    assert "--confirm" in result.stdout
    assert "--dry-run" in result.stdout


def test_find_struggles_help_runs() -> None:
    result = _run("scripts/find_struggles.py", "--help")
    assert result.returncode == 0
    assert "--min-lapses" in result.stdout


def test_generate_cards_help_runs() -> None:
    result = _run("scripts/generate_cards.py", "--help")
    assert result.returncode == 0
    assert "--need" in result.stdout
    assert "--query" in result.stdout


def test_build_index_module_loadable() -> None:
    """Importable as a module — catches syntax errors that --help would miss
    only after argparse touches them."""
    spec = importlib.util.spec_from_file_location(
        "build_index_check", REPO_ROOT / "scripts" / "build_index.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_index_check"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("build_index_check", None)
    assert hasattr(module, "main")
    assert hasattr(module, "estimate_tokens")
    assert hasattr(module, "estimate_cost")


def test_estimate_cost_small_model() -> None:
    """Check the cost arithmetic in build_index."""
    spec = importlib.util.spec_from_file_location(
        "build_index_check2", REPO_ROOT / "scripts" / "build_index.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_index_check2"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("build_index_check2", None)

    cost = module.estimate_cost(1_000_000, "text-embedding-3-small")
    assert abs(cost - 0.02) < 1e-9
    cost_large = module.estimate_cost(1_000_000, "text-embedding-3-large")
    assert abs(cost_large - 0.13) < 1e-9
