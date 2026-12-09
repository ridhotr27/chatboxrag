# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - unreleased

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

### Known limitations

See the list in the [README](README.md#known-limitations). The main ones: the default model
`qwen2:0.5b` is demo quality; indexing is slow on a CPU; no OCR; the evaluation behind the defaults
is small (40 answerable and 12 out-of-document questions, 3 academic PDFs).

### Note on defaults

The defaults may change in 0.1.x after a follow-up evaluation. That evaluation suggested
`recursive` with 500 / 50 / `top_k` 5 instead of 800 / 80 / 4, but only on the "right text anywhere
in the results" measure and with weak evidence, so 0.1.0 keeps 800 / 80 / 4.

[0.1.0]: https://github.com/ridhotr27/chatboxrag/releases/tag/v0.1.0
