# ARCHITECTURE.md

This document explains how `ukrainian-anki-rag` is structured, why each
choice was made, and how to extend the system without breaking the
Open–Closed Principle (OCP) it is built around.

## Goals

1. **Index a personal Anki collection** plus an external Ukrainian sentence
   corpus (Tatoeba) and use them as RAG context.
2. **Detect struggles** — cards with low ease / high lapse counts — and
   feed them as `CardNeed`s into the system.
3. **Generate new cards** that target a need (vocab in fresh context,
   missing prerequisites, grammar patterns) and write them back to Anki as
   CSV + tags on the collection.
4. **Stay extensible**: adding a new source, transform, retrieval
   strategy, or generator must require only new files plus a new
   `@provide` method — never edits to existing modules.

## Why the stack

| Choice | Why |
| --- | --- |
| **LlamaIndex** | Battle-tested RAG primitives: `IngestionPipeline` with cached transformations, `VectorStoreIndex`, `QueryFusionRetriever` with reciprocal-rank dedup. We do not roll our own. |
| **DuckDB vector store** | Single local file, official LlamaIndex integration (`llama-index-vector-stores-duckdb`), fast, multi-table (one table per namespace). `sqlite-vec` was considered and rejected: no official LlamaIndex adapter, custom code would have violated "use what fits". |
| **dishka (DI container)** | Type-safe, scope-aware, no global registries. `Scope.APP` for expensive long-lived objects (indices, embedding models); `Scope.REQUEST` for per-operation objects (retrievers, generators). Override-by-replacement makes testing trivial. |
| **`anki` Python module** | Official, schema-stable across Anki versions, handles reads *and* tag writes. Replaces both AnkiConnect (HTTP overhead, requires Anki running) and raw SQLite reads (brittle to schema churn). |
| **`text-embedding-3-small`** | $0.02 per 1M tokens. Total cost to index ~2000 cards plus ~50K Tatoeba sentences is ~$0.03. Re-runs are free thanks to `IngestionPipeline` content hashing. |

## Layer diagram

```
┌──────────────────────────────────────────────────────────────┐
│ Orchestrator   src/orchestrator.py                           │
│   fulfill(need) → strategy[need.kind] → generator[need.kind] │
├──────────────────────────────────────────────────────────────┤
│ StrategiesProvider, GeneratorsProvider     Scope.REQUEST     │
│   GrammarTargetStrategy, VocabContextStrategy,               │
│   PrerequisiteStrategy, OpenAIDirect, OpenAICorpusAdapt,     │
│   OpenAIPatternModeled                                       │
├──────────────────────────────────────────────────────────────┤
│ IndexProvider                              Scope.APP         │
│   OpenAIEmbedding, CardsIndex, CorpusIndex                   │
├──────────────────────────────────────────────────────────────┤
│ PipelineProvider                           Scope.APP         │
│   IngestionPipeline per namespace                            │
├──────────────────────────────────────────────────────────────┤
│ SourcesProvider, TransformsProvider, AnkiProvider            │
│   AnkiCollectionSource, TatoebaSource,                       │
│   AnkiHtmlClean, LanguageTag, PatternAnnotate                │
└──────────────────────────────────────────────────────────────┘
```

Each layer is a `dishka.Provider` class. The container is composed once in
`src/di.py::build_container()`:

```python
container = make_container(
    AnkiProvider(),
    SourcesProvider(),
    TransformsProvider(),
    PipelineProvider(),
    IndexProvider(),
    StrategiesProvider(),
    GeneratorsProvider(),
)
```

## Ingestion data flow (build_index.py)

```
collection.anki2                  data/tatoeba_uk_en.tsv
       │                                  │
       ▼                                  ▼
AnkiCollectionSource               TatoebaSource
   namespace="cards"                  namespace="corpus"
       │                                  │
       └──────────── Documents ───────────┘
                       │
                       ▼
               IngestionPipeline   (per namespace)
                 ├ AnkiHtmlClean   (cards only)
                 ├ LanguageTag
                 ├ PatternAnnotate
                 └ OpenAIEmbedding
                       │
                       ▼
                DuckDBVectorStore
                 ├ table "cards"
                 └ table "corpus"
                       │
                       ▼
              VectorStoreIndex × 2
              (CardsIndex, CorpusIndex)
```

The pipeline cache hashes `(node, transform_chain)`. Re-running over an
unchanged source is a no-op; only new or modified nodes are re-embedded.

## Request data flow (generate_cards.py)

```
CardNeed (kind, query, target_count)
       │
       ▼
Orchestrator.fulfill()
       │
       ├──► strategies[kind].build_retriever()   (Scope.REQUEST)
       │       │
       │       ▼
       │     BaseRetriever (e.g. QueryFusionRetriever[cards, corpus])
       │       │
       │       ▼
       │     list[NodeWithScore]
       │
       ▼
generators[kind].generate(need, nodes)
       │
       ▼
list[CardDraft]
       │
       ▼
src/output.py::write_csv()   +   src/anki/access.py::add_tags()
       │                                │
       ▼                                ▼
output/<ts>.csv                  collection.anki2 (tags only)
```

## Scopes explained

- `Scope.APP` — created once per container, lives for the whole process.
  Used for: `Config`, `OpenAIEmbedding`, `openai.OpenAI` client, `Collection`,
  `CardsIndex`, `CorpusIndex`, all `Source` implementations, all
  `TransformComponent` instances, all `IngestionPipeline`s. These are
  expensive to build and stateless from a per-request perspective.
- `Scope.REQUEST` — created per `with container() as ctx:` block. Used
  for: `RetrievalStrategy` instances, `BaseRetriever` instances,
  `Generator` instances, the `by_kind` dispatch dicts. Each call to
  `orchestrator.fulfill()` opens a fresh request scope.

CLI scripts call `with container() as ctx: ctx.call(fulfill, ...)`, so
each invocation gets a clean request scope while the indices stay loaded.

## Extending the system (OCP recipes)

### Add a new Source

1. Create `src/sources/my_source.py`:
   ```python
   class MySource:
       namespace = "my_namespace"
       def load(self) -> Iterable[Document]: ...
   ```
2. Add to `src/providers/sources.py`:
   ```python
   @provide(scope=Scope.APP)
   def my_source(self, cfg: Config) -> MySource:
       return MySource(cfg)
   ```
3. If it needs its own index, add a NewType in `src/types.py` and an
   `@provide` in `IndexProvider`.

No edits to existing sources, providers, or strategies are required.

### Add a new Strategy + Generator

1. Create `src/strategies/my_strategy.py` with a `kind` field and a
   `build_retriever()` method.
2. Add `@provide(scope=Scope.REQUEST)` in `StrategiesProvider`.
3. Extend the `by_kind` dict to include the new strategy.
4. Mirror the same in `src/generators/` and `GeneratorsProvider`.
5. Add `kind` to the `NeedKind` literal in `src/needs.py`.

The orchestrator picks up the new kind automatically because it dispatches
through the injected `dict[str, RetrievalStrategy]` and `dict[str, Generator]`.

### Replace the embedding model

Override `IndexProvider` for the duration of a test or notebook:

```python
class LargeEmbeddingProvider(Provider):
    @provide(scope=Scope.APP)
    def embed_model(self, cfg: Config) -> BaseEmbedding:
        return OpenAIEmbedding(model="text-embedding-3-large")
```

Pass `LargeEmbeddingProvider()` instead of `IndexProvider()` to
`make_container()`. No production code changes.

## Testing strategy

`tests/conftest.py` exposes mock providers (`MockAnkiProvider`,
`InMemorySourcesProvider`, etc.) that replace expensive or
filesystem-bound dependencies. Each test composes the exact providers it
needs:

```python
container = make_container(
    MockAnkiProvider(),
    InMemorySourcesProvider(),
    TransformsProvider(),
    InMemoryIndexProvider(),
    StrategiesProvider(),
    MockGeneratorsProvider(),
)
```

The "OCP smoke test" (`tests/test_ocp.py`) registers a `DummyProvider`
that contributes one extra `Source` and asserts it appears in the
container without any other change.

## File map

```
src/
├── di.py            # build_container()
├── config.py        # pydantic-settings Config
├── needs.py         # CardNeed, CardDraft dataclasses
├── types.py         # CardsIndex, CorpusIndex NewTypes
├── orchestrator.py  # @inject fulfill(need)
├── output.py        # CSV writer
├── anki/            # path detection + Collection wrapper (read + tag write)
├── sources/         # Source implementations + base Protocol
├── transforms/      # TransformComponent subclasses
├── strategies/      # RetrievalStrategy implementations + base Protocol
├── generators/      # Generator implementations + base Protocol
└── providers/       # One Provider class per layer

scripts/             # CLIs (fetch_tatoeba, build_index, find_struggles, generate_cards)
notebooks/iterate.ipynb   # eval + tuning, imports src/
data/                # index.duckdb + tatoeba_uk_en.tsv (gitignored)
output/              # generated CSVs (gitignored)
tests/               # pytest with MockProviders in conftest.py
```
