# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - unreleased

### Added

- `ask()` and `stream()` choose between documents and tables when there are both
  (`source="auto"`, the default). Rules look at the words of the question; the words are English.
  `Answer.route` says what was chosen and why. When the rules cannot decide, the chat model is
  asked (one short extra call), if it has more than 1 billion parameters or you set
  `llm_size_class` to `small`, `medium` or `large`. Otherwise the documents are used and
  `Answer.route.guessed` is true; `source="table"` or `source="documents"` decides.
- `add_table(description=..., columns={"disc_pct": "discount in percent"})` explains a table to the
  model that writes the SQL. Column meanings can also be in `<file stem>.columns.json` next to the
  table file.
- `add(description=...)` describes a document. Without it, a description is made from the title,
  the headings and the frequent words, or by the chat model with `add(describe="model")`;
  `document_info()` shows it.

- `describe_table()` and `describe_document()` change the description of a table or document that
  is already in the index, and the meanings of table columns. Nothing is imported or embedded again.
- `recommend()` gives more advice: whether the chat model fits this computer (memory, and whether
  Ollama runs it on the GPU), how many earlier turns fit, which table columns need a description,
  and whether the chat model helps to choose between documents and tables. It is rule-based and
  unverified, and never calls or loads a model.
- `chunking="page"`: one chunk per page; a page longer than `chunk_size` is split inside the page.
  `parent_chunking="page"` uses whole pages as parents. Both default to `chunk_size` 3600 and
  `top_k` 3.
- `recommend()` looks at the stored documents: page, paragraph and sentence lengths, language per
  page (English, Indonesian or other), and a dry run of the chunking methods without embedding.
  It says which method to test with `compare()`, and whether another embedding model suits the
  language or length of the text. New fields: `documents_advice` and `embedding_advice`. This is
  advice only and is never applied.
- `recommend(test_embeddings=True)` (experimental) ranks the installed embedding models on your
  own documents, without written questions. The chat model writes questions from a sample of passages, and each
  model searches the same small index for them. The result is in `embedding_test` (new types
  `EmbeddingTest` and `EmbeddingScore`). It takes a few minutes, never changes your index or
  models, and never downloads a model. Options: `candidates`, `sample` and `progress`. The test
  makes differences look bigger than they are, so gaps of up to about 10% are shown as close.
- `recommend(apply=True)` applies the recommended settings that you did not set yourself. It never
  changes the models and never runs `reindex()`. `Recommendation` has the new fields
  `model_advice`, `history_advice`, `tables_advice`, `routing_advice`, `applied` and `skipped`.

### Changed

- `recommend()` judges the language of all pages instead of the first 20,000 characters. Mixed text
  now counts as not English (3 characters per token). The warning about text that is not English is
  now in `embedding_advice`, and is left out when the embedding model is multilingual.
- **The default chat model is now `qwen2.5:7b`** (it was `qwen2:0.5b`). Run `ollama pull qwen2.5:7b`
  (4.7 GB; it needs about 5 to 6 GB of free memory). Without it, `ask()` raises an error that
  says so. To keep the old model: `ChatboxRAG(llm="ollama:qwen2:0.5b")`. A small computer can use
  a smaller model such as `qwen2.5:3b`. An index saved with 0.1.0 still opens with the model it was
  saved with. The embedding model is unchanged (`nomic-embed-text`).
- **`top_k` now defaults to 12** (it was 4) for `recursive`, `paragraph` and `paragraph_group`.
  On 59 research papers, search found the right text for 41 of 58 questions instead of 20. Answers
  take longer (about 6 s instead of 2 s on a mid-range GPU). `parent_child` keeps 4 and `page`
  keeps 3. Nothing needs to be indexed again; set `top_k=4` for the old behaviour.
- **`num_ctx` now defaults to 6144** (it was 4096), so 12 chunks and 3 earlier turns fit. With
  `qwen2.5:7b` this uses about 260 MB more memory, at the same speed.
- `recommend()` may advise up to 12 chunks (it was at most 4). It still advises at most 4 for
  `parent_child` and 3 for whole pages, and fewer for small models.

## [0.1.0] - 2026-12-13

First release. Alpha: the API may change in 0.1.x.

### Included

- `ChatboxRAG`: `add()` PDFs (one file, a list or a folder), `ask()`, `stream()`, `search()`,
  `remove()`, `documents`, `document_info()`, `check()`. Answers come with their sources (file, page).
- Local models only, through Ollama. Defaults `ollama:qwen2:0.5b` and `ollama:nomic-embed-text`.
  `-cloud` models are refused; a non-local `base_url` warns. The package never downloads models.
- Chroma index in memory, always accessed through one small interface.
- Chunking methods: `recursive`, `paragraph`, `paragraph_group`, `parent_child`, custom chunkers
  (`register_chunker`), and `join_pages`.
- Settings: `RAGConfig`, `configure()`, `get_config()`, `show_config()`, `recommend()` (rule-based
  advice), `reindex()`, stale-index detection, batched embedding with `progress`.
- Prompt rules: `add_prompt()`, `add_preset()`, `list_prompts()`, `remove_prompt()`,
  `clear_prompts()`, `preview_prompt()`, per-call `prompts=`, and a custom template.
- Persistence: `save()` / `ChatboxRAG.load()` (a folder of plain files), `export()` /
  `import_file()` (one `.rag` file), `inspect_index()`. No pickle. SHA-256 checksums, size and
  compression-ratio limits, atomic writes. `base_url` is never stored.
- Typed package (`py.typed`), Python 3.11 and newer.

### Added after 0.1.0rc1

- `evaluate(questions)`: test your own questions with correct answers (a list, or a CSV or JSON
  file). Reports "search correct", index and search times, and what search missed. With
  `answers=True` it also asks each question and reports "answer correct" and "I don't know"
  correct, why answers failed, and answer and judge times. The answer check is approximate: see
  the README for its measured limits.
- `compare(questions, configs=[...])`: test several `RAGConfig` objects on the same questions and
  pick the best, without changing your index.
- `RAGConfig(llm=..., embeddings=...)`: a config can now choose the models (names only).

### Fixed after 0.1.0rc1

- PDFs with only an owner password (they restrict printing or editing and open without a
  password in a viewer) are now read instead of raising `EncryptedPDFError`. New dependency:
  `cryptography`, which `pypdf` needs for AES.
- Thinking is turned off for chat models given by name, so thinking models such as `qwen3.5:9b`
  no longer return empty answers. An empty answer now gives a warning.
- `qwen3-embedding` gets the query instruction its model card asks for. Existing indexes need no
  `reindex()`: only questions change.
- Search could return wrong results without an error, and `save()` / `export()` could fail with
  "Error finding id", after many indexes in one process (for example many `reindex()` or
  `compare()` calls). Chroma 1.5 dropped in-memory indexes from a too-small cache; ChatboxRAG now
  makes that cache large enough, and warns if it cannot.

### Known limitations

See the list in the [README](README.md#known-limitations). The main ones: the default model
`qwen2:0.5b` is demo quality; indexing is slow on a CPU; no OCR; the evaluation behind the defaults
is small (40 answerable and 12 out-of-document questions, 3 academic PDFs).

### Note on defaults

The defaults may change in 0.1.x after a follow-up evaluation. That evaluation suggested
`recursive` with 500 / 50 / `top_k` 5 instead of 800 / 80 / 4, but only on the "right text anywhere
in the results" measure and with weak evidence, so 0.1.0 keeps 800 / 80 / 4.

[0.1.0]: https://github.com/ridhotr27/chatboxrag/releases/tag/v0.1.0
