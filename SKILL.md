---
name: ukrainian-anki-rag
description: Surface struggling Ukrainian Anki cards and generate new ones (vocabulary in fresh context, prerequisites, grammar drills) from your collection plus the Tatoeba corpus.
when_to_use:
  - User asks Claude to find Anki cards they are struggling with.
  - User wants new Ukrainian vocab, grammar, or prerequisite cards generated for their collection.
  - User mentions building, refreshing, or querying the local index of their Anki deck plus Tatoeba.
---

# ukrainian-anki-rag

A Python skill that wraps the user's Ukrainian Anki collection plus the
Tatoeba UK-EN corpus into a LlamaIndex-powered RAG pipeline. It surfaces
struggling cards, generates new cards (via OpenAI `gpt-4o-mini`), writes
a TSV ready for Anki import, and back-tags source notes.

## Pre-flight checks

Before doing anything that opens the collection:

1. **Anki must be closed.** The desktop app holds an exclusive SQLite
   lock; the Python `anki` module will raise if it is open.
2. The project virtualenv exists at `.venv` (re-create with `uv venv` and
   `uv pip install -e ".[dev]"` if missing).
3. `OPENAI_API_KEY` is set in `.env` or the environment (powers both
   embeddings and chat generation).

## Entry points

```bash
source .venv/bin/activate

# 1. (Optional, once) download the Tatoeba UK-EN sentence pairs.
python scripts/fetch_tatoeba.py

# 2. Build the indices. Prints token + $ estimate; refuses to run when
#    the estimate exceeds Config.cost_guard_threshold_usd unless
#    --confirm is passed.
python scripts/build_index.py --dry-run        # estimate only
python scripts/build_index.py --confirm        # actually embed

# 3. List struggling cards.
python scripts/find_struggles.py --min-lapses 3 --max-ease 2000 --format table

# 4. Generate new cards for a need. Output: a TSV under output/, ready
#    for Anki "File > Import" (tab-separated, fields: front, back, tags).
python scripts/generate_cards.py --need vocab --query "instrumental case" --count 5
python scripts/generate_cards.py --need grammar --query "perfective vs imperfective" --count 6
python scripts/generate_cards.py --need prereq --query "noun cases" --count 4 --write-tag prereq_noun_cases
```

`--need` dispatches to the matching strategy + generator pair:

| `--need`  | Strategy                | Generator              |
| --------- | ----------------------- | ---------------------- |
| `grammar` | `GrammarTargetStrategy` | `OpenAIDirect`         |
| `vocab`   | `VocabContextStrategy`  | `OpenAICorpusAdapt`    |
| `prereq`  | `PrerequisiteStrategy`  | `OpenAIPatternModeled` |

All generators target OpenAI `gpt-4o-mini` by default (`Config.llm_model`).

## How the architecture is laid out

Read `ARCHITECTURE.md` first. The short version:

- Five DI-managed layers (sources, transforms, indices, strategies +
  retrievers, generators) plus an orchestrator. Every layer is a
  `dishka.Provider`; `src/di.py::build_container()` composes the
  application.
- Adding a new source / transform / strategy / generator is a new file
  plus a new `@provide` method — never an edit to existing code.
- DuckDB single-file vector store at `data/index.duckdb` holds two tables
  (`cards`, `corpus`).
- LlamaIndex's `IngestionPipeline` caches `(node, transform_chain)` so
  re-runs over unchanged documents are no-ops. **Each transform must
  override `class_name()`** — the default `"base_component"` aliases
  every transform under one cache key.

## Tests / lint / types

```bash
pytest          # full suite
mypy src/ scripts/
ruff check . && ruff format .
```

## Known gotchas (also in CLAUDE.md)

- Anki must be closed before any script that touches the collection.
- `col.save()` is deprecated in modern Anki — autosave is the default; we
  call it inside try/except for backward compat.
- Generators are no-ops when `OPENAI_API_KEY` is unset. The same key
  powers embeddings, so indexing fails first if you forget it.
- `find_cards("")` returns every card; deck filter is
  `find_cards('deck:"Default"')`.
- The cost guard in `build_index.py` aborts on dry estimates over
  `Config.cost_guard_threshold_usd`. Override with `--confirm` or raise
  the threshold in `.env`.
