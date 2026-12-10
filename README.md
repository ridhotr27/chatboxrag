# ChatboxRAG

Ask questions about your PDF files with a local language model. ChatboxRAG reads the PDFs, splits them into chunks, stores them in a small search index (Chroma) and, for each question, hands the best-matching chunks to a model running on your own computer through [Ollama](https://ollama.com).

Version 0.1.0, an early release. The design is in [docs/SPEC.md](https://github.com/ridhotr27/chatboxrag/blob/main/docs/SPEC.md).

## What it is, and what it is not

It is a small Python library: add PDFs, ask questions, get an answer and the pages it came from. It runs on your machine, keeps the index in memory unless you save it, and never downloads models for you.

It is not a chat application (there is no conversation history in 0.1), not an OCR tool (scanned PDFs without a text layer cannot be read), and not tuned yet: the default model is a tiny demo model and the defaults rest on a small test (see [Models](#models) and [Chunking methods](#chunking-methods)).

## Privacy

With the defaults, nothing leaves your machine.

- Models run through a local Ollama server only. There are no cloud providers.
- Cloud model names (`-cloud` tags, which Ollama would run on ollama.com) are refused with an error.
- If you point `base_url` at a server that is not on your machine, ChatboxRAG logs a warning: your document text and questions are sent to that server.
- The package never downloads models. If one is missing, it warns and `ask()` raises an error that tells you what to pull.
- PDF text is treated as untrusted input and is placed inside `<context>` tags in the prompt, but a language model can still be influenced by what a document says.

## Requirements

- Python 3.11 or newer (checked on 3.11 and 3.13).
- [Ollama](https://ollama.com), running, with the two default models pulled:

```bash
ollama pull qwen2:0.5b
ollama pull nomic-embed-text
```

**On an older Mac** where the native Ollama app does not run (it needs macOS 14), use Docker instead:

```bash
docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
docker exec ollama ollama pull qwen2:0.5b
docker exec ollama ollama pull nomic-embed-text
# later:
docker stop ollama
docker start ollama
```

Docker on a Mac runs on the CPU only, which is slow (see [Speed](#speed)).

## Install

```bash
pip install --prefer-binary chatboxrag
```

`--prefer-binary` avoids building packages from source. It matters on an Intel Mac, where some dependencies (for example `bcrypt` 5.1.0) have no wheel and the build fails.

## Quick start

```python
from chatboxrag import ChatboxRAG

rag = ChatboxRAG()                     # qwen2:0.5b and nomic-embed-text through local Ollama
print(rag.check().ok)                  # is Ollama reachable, are both models installed?

rag.add("report.pdf")                  # one file, a list of files, or a folder
print(rag.documents)                   # a property, not a method: ["report.pdf"]

answer = rag.ask("When is the workshop closed?")
print(answer.text)
for source in answer.sources:          # the chunks the model was given, best first
    print(source.file, source.page, round(source.score, 3))

for piece in rag.stream("Summarize the main finding."):   # text arrives piece by piece
    print(piece, end="")

hits = rag.search("workshop", k=3)     # retrieval only, no language model
print(hits[0].text)

rag.ask("What is on page 2?", files="report.pdf")   # limit a question to one document
rag.remove("report.pdf")                            # True if it was indexed
```

`add()` returns one `AddResult` per file (`added`, `replaced` or `skipped`). A file with the same content is skipped; the same name with different content replaces the old version. `documents` is a property; `document_info()` is a method and gives pages, chunks and parents per document.

Indexing is slow on a CPU, so for a big file pass `progress=True` (a line on stderr) or a function `progress(done, total)`; raising an exception inside that function cancels the run and leaves the index unchanged.

## Models

| Role | Default | Notes |
|---|---|---|
| Chat model | `ollama:qwen2:0.5b` | Small and fast, but **demo quality** |
| Embeddings | `ollama:nomic-embed-text` | Questions and chunks must use the same embedding model |

A model name without a tag means `:latest`. Pass models as `ChatboxRAG(llm="ollama:<model>", embeddings="ollama:<model>")`.

**How good is `qwen2:0.5b`?** In a small test (40 answerable questions and 12 questions whose answers are not in the documents, on 3 academic PDFs), it answered 13 of 40 correctly when the retrieval settings were the best of those tried, and 8 to 12 of 40 with other settings. This is an automatic, strict check, so the true figure is probably somewhat higher, but the model is clearly weak. It refused 0 or 1 of the 12 out-of-document questions and did not follow prompt rules for refusing. Use it to try the library, not to rely on the answers.

**Larger models.** For real use, a larger model than `qwen2:0.5b` should answer better. A 3B model is a sensible first step on a CPU; models of about 7B or more (which `recommend()` suggests when it sees a very small model) need a fast machine or a GPU and are very slow on a CPU. **I have not tested any of these models yet** (that is part of the follow-up evaluation), so the names below are examples, not recommendations. A bigger model also needs more memory.

```bash
ollama pull llama3.2:3b      # or: ollama pull qwen2.5:3b   (both untested)
```

```python
rag = ChatboxRAG(llm="ollama:llama3.2:3b")
```

### Speed

Measured with Ollama in Docker on a 4-core Intel CPU, no GPU:

| Step | Measured |
|---|---|
| Embedding (indexing) | about 2.7 chunks per second at the default chunk size |
| A 300-page PDF | 630 s with 500-character chunks, about 35 minutes per 1,000 pages |
| Answer from `qwen2:0.5b` | about 1 word per second; a short answer takes 5 to 30 s |
| Search (retrieval only) | about 0.1 s |

Native Ollama, a GPU or a smaller model will be much faster. Expect these numbers to differ on your hardware.

## Settings

Settings live in `RAGConfig` and can be given to the constructor or changed later with `configure()`. A setting you do not set uses its fallback (explicit setting, then the recommendation, then the fallback).

```python
from chatboxrag import ChatboxRAG, RAGConfig

rag = ChatboxRAG(config=RAGConfig(chunk_size=500, chunk_overlap=50, top_k=5))

rag.show_config()                  # prints the settings, marks changed ones with *, and says if the index is stale
settings = rag.get_config()        # the same as a dict; no network call
print(settings["top_k"])

change = rag.configure(top_k=3)    # validated first; if anything is wrong, nothing changes
print(change.changed, change.needs_reindex)

rec = rag.recommend()              # rule-based advice from the model sizes and your text; applies nothing
print(rec.explain())
rag.configure(**rec.settings)
```

Fallbacks: `recursive` chunking, 800 characters, overlap 80, `top_k` 4, temperature 0, `num_ctx` 4096, `max_tokens` 256, `min_score` off. For `parent_child`: parents of 800, children of 300, overlap 30, `top_k` 4.

`recommend()` is arithmetic on rules (model size, context window, embedding limit, language), not a measurement. It is labelled "rule-based, unverified". It does not suggest `min_score`.

### Stale index and `reindex()`

The index remembers the chunking settings and the embedding model that built it. When you change one of them, the index is **stale**: `needs_reindex` is `True`, `ask()`, `stream()` and `search()` still work with the old index but warn, and `add()` refuses until you call `reindex()`. Setting the value back clears the flag.

```python
rag.configure(chunk_size=500)
if rag.needs_reindex:
    rag.reindex(progress=True)     # rebuilds from the stored pages; old index kept if it fails
```

`reindex()` needs the PDF text stored with the index (kept in memory, and in save folders and `.rag` files). It re-embeds everything, so it takes as long as the first `add()`.

| Needs `reindex()` | Applies at once |
|---|---|
| `chunking`, `chunk_size`, `chunk_overlap`, `join_pages`, `min_chunk_chars`, `group_size`, `overlap_paragraphs`, `overlap_sentences`, `child_size`, `child_overlap`, `parent_chunking`, `embeddings` | `top_k`, `min_score`, `llm`, `temperature`, `num_ctx`, `max_tokens`, `seed`, `keep_alive`, `prompt_template`, `llm_size_class` |

`base_url` can only be set in the constructor (and in `load()`); `configure(base_url=...)` raises an error, because a different server changes which models exist and where your text goes.

## Chunking methods

Choose with `RAGConfig(chunking=...)`:

| Method | What it does | When to use it |
|---|---|---|
| `recursive` (default) | Splits at paragraph, line, sentence and word boundaries up to `chunk_size` | A safe general default |
| `paragraph` | One chunk per detected paragraph; tiny ones are joined; long ones are split at sentences | Text with clear paragraphs |
| `paragraph_group` | A fixed number of paragraphs per chunk (`group_size`), optionally overlapping | When one idea spans several paragraphs |
| `parent_child` | Small child chunks are embedded for matching; the larger parent text is what the model reads | When matching needs precision but the answer needs context |
| custom | Your own class, registered with `register_chunker(name, cls)`, or a `Chunker` object passed as `chunking=` | Anything else |

`join_pages=True` joins pages before splitting so a chunk can cross a page break (`page_end` then differs from `page`).

**What the small test showed (weak evidence).** On 40 questions, how often the right text appeared anywhere in the returned chunks:

| Configuration | Right text anywhere | At rank 1 | In the top 2 |
|---|---|---|---|
| recursive, 500 / 50 / top 5 | 78% | 32% | 55% |
| recursive, 800 / 80 / top 4 (the current default) | 68% | 35% | 60% |
| parent_child, 800 / 300 / top 4 | 75% | 45% | 65% |
| parent_child, 2000 / 400 / top 2 (the old default) | 57% | 32% | 57% |

So 500 / 50 / 5 was better only at "right text anywhere in the results", and not at rank 1 or rank 2. One question is 2.5 points, and differences below about 10 points (4 questions) are noise. The evaluation also suggested that very large chunks with a small `top_k` (1000 to 1400 characters, top 3) do worse, and that `join_pages` and the paragraph methods made no consistent difference. **The defaults are unchanged in 0.1.0**; a follow-up evaluation will decide, and they may change in 0.1.x. If you want to try the suggestion, use `RAGConfig(chunk_size=500, chunk_overlap=50, top_k=5)`.

This was a small test: 40 answerable questions, 12 out-of-document questions, 3 academic PDFs, one machine, one tiny model.

## Prompt rules

Rules are plain sentences the model must follow; you never write placeholders. Retrieved text is always wrapped in `<context></context>` tags.

```python
rag.add_prompt("Answer in one short sentence.")
rag.add_preset("strict")               # presets: strict, concise, same_language, quote_first, extract
print(rag.list_prompts())              # {1: "Answer in one short sentence.", 2: ...}
rag.remove_prompt(1)                   # by number, starting at 1
print(rag.preview_prompt("What is the deadline?"))   # the exact prompt, without calling the model

answer = rag.ask("What is the deadline?", prompts="Answer in French.")   # extra rules for this call only
rag.clear_prompts()
```

More than five rules only produce a warning (small models follow five or fewer more reliably). A full custom template (advanced) goes through `set_prompt_template()` and must contain exactly `{context}` and `{question}`; `reset_prompt_template()` goes back to the built-in one. The built-in prompt already tells the model to say it does not know if the context lacks the answer. In the small test, a small model did not follow such rules reliably (see [Models](#models)).

### Presets

A preset is a ready-made set of rules. There are five:

| Preset | Rules it adds |
|---|---|
| `strict` | 1. `Answer only from the context; do not use outside knowledge.`<br>2. `If the context does not contain the answer, reply exactly: I don't know based on the document.` |
| `concise` | `Keep the answer short: one to three sentences.` |
| `same_language` | `Answer in the same language as the question.` |
| `quote_first` | `First quote the sentence from the context that supports the answer, then give the answer.` |
| `extract` | `Reply only with the requested value (a name, number or date), with no extra words.` |

Add a preset with `add_preset(name)`. Its rules are stored like your own and apply from the next question on. You can combine presets and your own rules; a preset rule that is already stored is not added twice, and an unknown name raises `ConfigError`.

```python
rag.add_preset("strict")
rag.add_preset("concise")
print(rag.list_prompts())              # three rules, numbered from 1
rag.remove_prompt(3)                   # removes the "concise" rule
rag.clear_prompts()                    # removes all stored rules
```

To use a preset for one call only, without storing it, pass its rules from `PROMPT_PRESETS`:

```python
from chatboxrag import PROMPT_PRESETS

answer = rag.ask("When is the deadline?", prompts=PROMPT_PRESETS["extract"])
```

`stream()` and `preview_prompt()` accept `prompts=` in the same way. Some presets pull against each other (`extract` asks for no extra words, `quote_first` asks for a quote), so do not combine those two. A rule is a request to the model, not a guarantee.

## Saving and sharing an index

Two ways to keep an index, for two purposes:

| | `save()` / `ChatboxRAG.load()` | `export()` / `import_file()` |
|---|---|---|
| Purpose | Your own backup, reopen later | Move or share documents between indexes |
| Format | A folder of plain files | One `.rag` file (a zip of the same files) |
| Whole index or part | Whole index | All documents, or only some (`files=`) |
| Prompt rules, settings | Saved, and restored by `load()` | Left out unless `include_prompts=True` / `include_settings=True` |
| Into an existing index | No, it opens a new object | Yes, adds to it; skips duplicates |
| Checked on read | Yes | Yes, with size limits |

```python
rag.save("my-index")                               # a folder
rag = ChatboxRAG.load("my-index")                  # same answers, no re-embedding

rag.export("papers.rag", files="report.pdf")       # one document, no prompts, no settings
other = ChatboxRAG()
other.import_file("papers.rag")                    # adds it; same-content documents are skipped
```

`load()` restores the saved prompt rules, prompt template and settings **without a warning**, because you made the folder. `import_file()` is different: if a `.rag` file brings prompt rules, a template or settings, it applies them and warns you, naming how many rules there are. Prompt rules are instructions to your model, so import only files you trust.

An import into an index that uses a different embedding model raises `EmbeddingMismatchError`, unless you pass `reembed=True` (which re-embeds the text and takes time). A different chunking setting is refused for a non-empty index.

Look inside a folder or `.rag` file without loading it (nothing is embedded, no model is needed):

```python
from chatboxrag import inspect_index

print(inspect_index("papers.rag"))                 # documents, counts, embedding model, size, prompt rules
```

### Timings

A synthetic index of 5,000 chunks with 768 numbers each (random vectors, no models; `python tests/bench_persistence.py`), on the same Intel Mac:

| Step | Time | Size |
|---|---|---|
| `save()` | 0.84 s | 20.3 MB |
| `ChatboxRAG.load()` | 3.5 s | |
| `inspect_index()` | 0.11 s | |
| `export()` | 1.6 s | 14.8 MB |
| `import_file()` | 3.6 s | |

`load()` rebuilds the in-memory index, about 1 second per 1,000 chunks. None of this re-embeds anything, which is the slow part (about 30 minutes for 5,000 chunks at 2.7 chunks per second).

## Security notes

- **No pickle.** Save folders and `.rag` files hold JSON, JSON lines and raw little-endian float32 numbers (`vectors.f32`). Nothing is loaded with pickle or `allow_pickle`.
- **Checksums detect damage, not forgery.** Every member of a save folder or `.rag` file has a SHA-256 in its manifest, which catches corruption and an edit to a single member. The file is **not signed**: someone who rewrites the manifest as well is not detected. Import only files you trust, and load only folders you made.
- **Index files are untrusted input.** They are read only through checked readers: member names, sizes, compression ratios, line counts, types and consistency are all verified, and a file that breaks a rule is rejected with `IndexFormatError`.
- **`base_url` is never stored.** A save folder or `.rag` file never contains the server address, and a file that does is rejected. The address can hold credentials (`http://user:password@host:11434`), is specific to one machine, and a shared file must not be able to point your questions (which contain document text) at a server you did not choose. `ChatboxRAG.load()` takes `base_url` as an argument, and `import_file()` uses the address of the object you call it on. See [docs/DECISIONS.md](https://github.com/ridhotr27/chatboxrag/blob/main/docs/DECISIONS.md).
- **Import limits.** By default `import_file()`, `load()` and `inspect_index()` accept at most 512 MiB in total, 128 MiB for each text member (pages, chunks, parents), 256 MiB for the vectors, and 2,000,000 chunks. Raise them for a file you trust:

```python
other.import_file("huge.rag", max_total_bytes=2 << 30, max_vector_bytes=1 << 30, max_chunks=5_000_000)
```

  The arguments are `max_total_bytes`, `max_text_bytes`, `max_vector_bytes` and `max_chunks`. Compression-ratio limits and the 1 MiB limit for the manifest stay fixed.
- **Existing files.** `save()` and `export()` refuse to overwrite anything unless you pass `overwrite=True`, and even then replace only a folder or file that ChatboxRAG wrote.

## Known limitations

These are the known limitations of 0.1.0 (also in [docs/BACKLOG.md](https://github.com/ridhotr27/chatboxrag/blob/main/docs/BACKLOG.md)).

1. **`configure()` under warnings-as-errors.** With `warnings.simplefilter("error")`, `configure()` can raise after the change was applied, because its warnings are emitted after the commit. "An error changes nothing" does not hold in that mode.
2. **Stale check compares embedding objects by class.** Two ready-made embedding objects of the same class but different settings look like the same model. Named models (`ollama:...`) are not affected.
3. **Close-order flag after a reindex swap.** If closing the old store fails after a swap, one internal flag is not reset. Cosmetic.
4. **Paragraph detection is a heuristic.** When a page has no blank lines, the layout fallback can miss paragraphs, and sentence splitting can split after abbreviations like "Dr.".
5. **Page borders (`join_pages`).** Its effect was inconsistent in the evaluation. A sentence that crosses a page break is split by default.
6. **Model size classes and the "demo quality" cut-off are unverified.** They are heuristics that set the context budget and the advice in `recommend()`.
7. **`parent_child` counts.** `n_chunks` and `documents` information count children, not parents; `document_info()` shows both.
8. **Scanned PDFs: no OCR.** A PDF with more than 80% empty pages raises `EmptyPDFError`. With fewer empty pages, they are skipped and only a log message gives the count, without naming the pages, so you can lose pages without noticing.
9. **Indexing is slow on a CPU.** About 2.7 chunks per second in Docker on an Intel i5.
10. **The default model `qwen2:0.5b` is demo quality.** It answers wrongly even when the right text was found and ignores prompt rules.
11. **`load()` rebuilds the index in memory.** About 1 second per 1,000 chunks. The index is in memory until you save it.
12. **The evaluation is small.** 40 answerable and 12 out-of-document questions on 3 academic PDFs. The defaults rest on weak evidence.
13. **Import under warnings-as-errors, and replace rollback.** `import_file()` can raise after documents were added in that mode. If a write fails after `replace=True` already replaced documents, only newly added documents are taken back.
14. **Reading a hostile `.rag` file can use a lot of memory.** The zip directory is parsed before the entry count is checked, and JSON members are held in memory (about four times their size). A file inside every limit can still need a few GB.
15. **Small write-safety gaps.** The folder reader checks for links and then opens the file (a local attacker racing between the two could swap it); the "no hard links" fallback of `export()` cannot be fully atomic.
16. **`load()` restores prompt rules silently** (see [Saving and sharing an index](#saving-and-sharing-an-index)); `import_file()` warns instead.
17. **`documents` is a property** while the other accessors (`document_info()`, `list_prompts()`) are methods.

## Troubleshooting

| Problem | What to do |
|---|---|
| `OllamaUnreachableError`, or `check()` says the server is not reachable | Start Ollama (`ollama serve`, the app, or `docker start ollama`). The default address is `http://127.0.0.1:11434`; set `OLLAMA_HOST` or pass `base_url=` for another. |
| `ModelNotInstalledError` | The message names the model and suggests close matches. Run `ollama pull <model>` (or `docker exec ollama ollama pull <model>`). ChatboxRAG never downloads models. |
| A warning "index was built with ... run reindex()" | You changed a chunking or embedding setting. Call `reindex()`, or set the old value back. |
| `add()` raises `ConfigError` about an out-of-date index | Same cause: call `reindex()` first. |
| `EmptyPDFError` | The PDF has no text layer (a scan). There is no OCR in 0.1; convert it with an OCR tool first. |
| `EncryptedPDFError` | Remove the password from the PDF first. |
| `EmbeddingMismatchError` on import or load | The file was built with another embedding model. Use the same model, or `import_file(..., reembed=True)`. |
| `IndexFormatError` | The folder or `.rag` file is damaged, unsafe or too big for the limits. Do not use files you do not trust. |
| Answers are wrong or ignore your rules | Try a larger model (see [Models](#models)); look at `answer.sources` and `search()` to see whether the right text was found. |
| Indexing takes very long | Use `progress=True`, a smaller PDF set, native Ollama or a GPU. |
| `pip install` fails building a package | Use `pip install --prefer-binary chatboxrag`, and a current pip. |

## Roadmap

Ideas, not promises (the full list is in [docs/BACKLOG.md](https://github.com/ridhotr27/chatboxrag/blob/main/docs/BACKLOG.md)):

- A follow-up evaluation: re-judge the doubtful answers, test `qwen2.5:1.5b` and a 3B model, then settle the final defaults.
- A larger and more varied evaluation, with non-academic documents and other embedding models.
- Other local servers with an OpenAI-compatible API (llama.cpp, LM Studio, vLLM), with an explicit opt-in for remote providers.
- A calibrated `min_score` that `recommend()` can suggest.
- Other file types (Markdown, HTML, text), other embedding models, and OCR as an optional extra.

## Development

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --prefer-binary -e ".[dev]"
pytest                          # unit tests (fake models only, no Ollama)
pytest -m ollama                # integration tests, need a running Ollama with the two models
ruff check . && ruff format --check .
mypy src
python -m build
```

Default tests use fake embedding and chat models and never call Ollama. Tests that need a real Ollama carry the `ollama` marker and are run by hand. Releasing is described in [RELEASING.md](https://github.com/ridhotr27/chatboxrag/blob/main/RELEASING.md); changes are listed in [CHANGELOG.md](https://github.com/ridhotr27/chatboxrag/blob/main/CHANGELOG.md).

## License

MIT. See [LICENSE](https://github.com/ridhotr27/chatboxrag/blob/main/LICENSE).
