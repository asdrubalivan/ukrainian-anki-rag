# CLAUDE.md — Conventions for Claude Code

Read this first whenever you (Claude) work on this repository. It captures
the non-obvious things that the code itself does not make explicit.

## Mental model in 3 sentences

This is a RAG pipeline that ingests an Anki collection plus the Tatoeba UK-EN
corpus into DuckDB-backed vector indices, retrieves context for a `CardNeed`,
and generates `CardDraft` objects written back to Anki. The architecture is
split into five layers, one `dishka.Provider` per layer, composed in
`src/di.py::build_container()`. The hard rule is **Open–Closed**: new
sources, transforms, strategies, or generators are added by writing a new
class plus a new `@provide` method — never by editing existing code.

## Always activate the venv first

Every command runs inside `.venv` at the repo root.

```bash
source .venv/bin/activate
```

If `.venv` is missing, recreate it: `uv venv --python 3.12 && uv pip install -e ".[dev]"`.

## Entrypoints

| Script | Purpose |
| --- | --- |
| `scripts/fetch_tatoeba.py` | Download + cache the Tatoeba UK-EN TSV into `data/`. |
| `scripts/build_index.py` | Run ingestion pipelines for all sources; populates `data/index.duckdb`. Prints token estimate and requires `--confirm` if it exceeds `Config.cost_guard_threshold_usd`. |
| `scripts/find_struggles.py` | Surface Anki cards with high lapse counts or low ease (i.e. cards you're struggling with). |
| `scripts/generate_cards.py` | End-to-end: build a `CardNeed`, route through the orchestrator, write `output/<timestamp>.csv` and back-tag the collection. |
| `notebooks/iterate.ipynb` | Eval/tuning notebook. Imports `src/`; never duplicates production logic. |

## How to add things (the OCP rules)

| To add a new... | Do this | Never |
| --- | --- | --- |
| Source (e.g. Wiktionary) | New file in `src/sources/`, add `@provide` in `src/providers/sources.py` returning a `Source`. Add a NewType + namespace if it gets its own index. | Edit `AnkiCollectionSource` or `TatoebaSource`. |
| Transform | Subclass `llama_index.core.schema.TransformComponent` in `src/transforms/`, add a `@provide` in `TransformsProvider`, wire it into the relevant `IngestionPipeline` in `PipelineProvider`. | Edit existing transforms. |
| Retrieval strategy | New file in `src/strategies/`, add `@provide` in `StrategiesProvider`, add to the `by_kind` dict. | Edit existing strategies or the orchestrator. |
| Generator | New file in `src/generators/`, add `@provide` in `GeneratorsProvider`, add to the `by_kind` dict. | Edit existing generators or the orchestrator. |

## Daily commands

```bash
pytest                              # Run unit + integration tests
mypy src/                           # Type check (strict; dishka is type-safe)
ruff check . && ruff format .       # Lint + format
python scripts/build_index.py --dry-run   # Smoke test ingestion
```

## Gotchas

- **Anki must be closed.** The `anki` Python module opens the collection's
  SQLite file with an exclusive lock; the GUI holds the same lock when
  running. Anything touching `Collection(path)` will raise unless Anki is
  shut down first.
- **DuckDB single-file, multi-table.** Both `cards` and `corpus` live in
  `data/index.duckdb` as separate tables. Never delete the file casually —
  re-embedding is cheap (~3¢) but not instant.
- **Embedding model is in `Config`.** Don't hardcode `text-embedding-3-small`
  in code; read it from the injected `Config`.
- **Cost guard is real.** `build_index.py` will refuse to run without
  `--confirm` if the token estimate predicts a charge above the configured
  threshold. Don't bypass it; raise the threshold in `.env` if needed.
- **Auto-commit policy.** Wave 1 used parallel git worktrees with feature
  branches. After all branches are merged, treat `main` as the canonical
  history.

## Where to look first when debugging

1. `src/orchestrator.py` — the request-time dataflow.
2. `src/di.py` — what's wired into the container.
3. The relevant `src/providers/<layer>.py` — how the suspect dependency is
   built.
4. `ARCHITECTURE.md` — the why, when the what isn't enough.
