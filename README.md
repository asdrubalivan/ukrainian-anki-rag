# ukrainian-anki-rag

A skill that indexes your Ukrainian Anki collection plus the Tatoeba UK-EN
sentence corpus, finds cards you're struggling with, and generates new cards
(vocab in fresh contexts, prerequisite gaps, grammar pattern targets) that get
written back to Anki as CSV + tags.

Built on [LlamaIndex](https://docs.llamaindex.ai/) for RAG and
[dishka](https://dishka.readthedocs.io/) for type-safe dependency injection.

## Quickstart

```bash
# 1. Create the project virtualenv (uv preferred; falls back to stdlib venv)
uv venv --python 3.12
source .venv/bin/activate

# 2. Install (editable + dev extras)
uv pip install -e ".[dev]"

# 3. Set credentials
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...

# 4. (Optional) Pull the Tatoeba corpus
python scripts/fetch_tatoeba.py

# 5. Build the index (cost guard prints estimated $ before embedding)
python scripts/build_index.py

# 6. Generate new cards from a need
python scripts/generate_cards.py --need vocab --query "instrumental case"
```

Make sure **Anki is closed** before running anything that touches the
collection — the SQLite file is locked while the desktop app is open.

## Documentation

- [`CLAUDE.md`](./CLAUDE.md) — Conventions and entrypoints for Claude Code
  contributors.
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Layer-by-layer architectural
  narrative, data flow, and the OCP rules for extension.
- [`SKILL.md`](./SKILL.md) — Skill manifest for the Claude Code skill loader.

## License

Code: see project license. Tatoeba corpus is CC-BY 2.0 FR.
