# ChatboxRAG

Python library: add PDFs, then ask questions using a local LLM (Ollama) and RAG (Chroma + semantic search). Import name `chatboxrag`, main class `ChatboxRAG`. MIT license, Python >=3.11.

The full design is in `docs/SPEC.md`. Do not copy it here. Known limitations and later ideas: `docs/BACKLOG.md`; when starting slice 11, copy the limitations into the README. Before implementing a task, read the spec section it touches (API, settings, recommendation formula, export format, build order). If the spec is unclear or a task would change a decision, stop and ask. If a decision changes, update `docs/SPEC.md` in the same change.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --prefer-binary -e ".[dev]"
pytest                          # unit tests (fake models only)
pytest -m ollama                # integration tests, need a running Ollama (manual)
ruff check . && ruff format --check .
mypy src
python -m build
```

Run `pytest`, `ruff` and `mypy` after every change and fix failures before reporting a task as done.

## Layout

`src/chatboxrag/`: `chat.py` (ChatboxRAG facade), `loaders.py` (PDF read + clean), `chunking.py`, `store.py` (Chroma behind a small interface), `graph.py` (LangGraph: retrieve -> route -> generate / no_answer), `models.py` (Ollama model names + checks), `recommend.py` (rule-based settings), `ingest.py` (batch embedding, progress, rebuild), `formats.py` (plain-file index format and its checks), `persist.py` (save folders, `inspect_index`), `export.py` (.rag files), `config.py`, `types.py`, `errors.py`. Tests live in `tests/`.

## Decisions already made (details in the spec)

- Vector DB: Chroma, always accessed through `store.py`, never directly from `chat.py` or `graph.py`.
- LLM and embeddings: local via Ollama only. Defaults `ollama:qwen2:0.5b` and `ollama:nomic-embed-text`.
- Retrieval: semantic (cosine). `min_score` is off (`None`) by default.
- Index is in memory by default; `save(path)` / `ChatboxRAG.load(path)` persist it.
- No chat history in v1. No `tune()` in v1. No OCR.
- The package never downloads models. It warns when a model is not installed and raises a clear error on `ask()`.

## Rules

- Public API is only what `src/chatboxrag/__init__.py` exports. Keep everything else internal.
- Type hints on all functions, docstrings on public ones.
- Do not add dependencies without asking. No cloud LLM or embedding providers.
- No pickle anywhere (save folders and `.rag` files use JSON, JSON lines and raw little-endian float32 `vectors.f32`; nothing loads numpy with `allow_pickle=True`). Index files are untrusted input: read them only through `formats.py`/`persist.py`/`export.py`, which check them. Never store `base_url` in a file (see `docs/DECISIONS.md`).
- Library code does not `print`, except `show_config()` and `progress=True`, which the user asked for. Use `logging`. Only `Recommendation.explain()` returns text for display.
- Keep `chat.py` a thin facade. Logic goes in the other modules, as pure functions where possible (`recommend.py` must be testable without any model).
- Every chunk carries metadata `file`, `file_hash`, `page`, `page_end` and the ID `{file_hash}:{chunk_index}`; `parent_child` children use `{file_hash}:{parent_index}.{child_index}` plus `parent_id` and `child_index`, and their parents are stored as plain text keyed by `parent_id`. Do not break this, export/remove/dedup depend on it.
- Setting precedence: explicit user setting > recommendation > fallback.
- Treat PDF text as untrusted input; it goes into the prompt.

## Testing rules

- Default tests use a fake embedding model and a fake chat model. Never call real Ollama in the default `pytest` run.
- Tests that need real Ollama carry the `ollama` marker.
- Only use shareable sample PDFs in `tests/data/`. Never commit private documents, Chroma folders or `.rag` files.
- New behavior comes with tests; export/import needs a round-trip test.

## Working style

- Work in small slices following the build order in the spec. For tasks that touch several modules, propose a plan first and wait for approval.
- LangChain, LangGraph, Chroma and Ollama client APIs change often. Check the installed version's docs or run a tiny script before relying on an API from memory.
- Do not commit or push unless asked. Keep diffs focused; no unrelated refactors.
- When finishing a task, say what changed, which checks passed, and anything left open.

## Gotchas

- Changing `chunk_size`, `chunk_overlap`, `embeddings` or any chunking setting (`chunking`, `join_pages`, `min_chunk_chars`, `group_size`, `overlap_paragraphs`, `overlap_sentences`, `child_size`, `child_overlap`, `parent_chunking`) makes the stored index out of date: `configure()` must flag `needs_reindex`, and `reindex()` rebuilds it.
- The question and the chunks must use the same embedding model. `nomic-embed-text` needs `search_query:` / `search_document:` prefixes (verify against its model card).
- Always set the Ollama context length (`num_ctx`) explicitly; the default can silently truncate chunks.
- A model name without a tag means `:latest`. `ollama:qwen2:0.5b` has a colon in the model part.
- Config errors (unknown provider, malformed name) raise immediately. Missing model or Ollama not running only warns until `ask()`.
- Do not read or modify `.env`, and never put API keys, private PDFs or real Chroma data in the repo.
