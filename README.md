# ChatboxRAG

Ask questions about your PDF files with a language model on your own computer. Ready to use in a few lines, easy to configure, and with the default setup nothing leaves your machine.

- **Ready to use:** add a PDF, ask a question, get an answer and the pages it came from.
- **Easy to configure:** change any setting in one line, or let `recommend()` suggest them.
- **Local and private:** models run through [Ollama](https://ollama.com). No cloud, no API keys.
- **Save and share:** keep your index, or send it to someone as one `.rag` file.

Version 0.1.0, an early release.

## Before you install

You need these first. ChatboxRAG does not install them for you.

### 1. Python 3.11 or newer

Get it from [python.org](https://www.python.org/downloads/) and check it with `python3 --version` (on Windows, `python --version`).

### 2. Ollama

Ollama is the program that runs the models. Install it and keep it running.

| System | How to install |
|---|---|
| macOS 14 or newer | Download from [ollama.com/download](https://ollama.com/download) and open the app |
| Windows | Download the installer from [ollama.com/download](https://ollama.com/download) |
| Linux | `curl -fsSL https://ollama.com/install.sh \| sh` |
| Older macOS | Use Docker (below) |

### 3. The two models

```bash
ollama pull qwen2:0.5b            # answers questions
ollama pull nomic-embed-text      # searches your documents
ollama list                       # both should be listed
```

### Using Docker instead

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/), start it, then:

```bash
docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
docker exec ollama ollama pull qwen2:0.5b
docker exec ollama ollama pull nomic-embed-text
```

After a restart, run `docker start ollama`.

## Install

Use a virtual environment so the packages stay separate from the rest of your system:

```bash
python3 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install --prefer-binary chatboxrag
```

For Jupyter, also run `pip install ipykernel` and select `.venv` as the kernel.

## Quick start

```python
from chatboxrag import ChatboxRAG

rag = ChatboxRAG()
print(rag.check().ok)                  # True when Ollama and both models are ready

rag.add("report.pdf", progress=True)   # one file, a list of files, or a folder
print(rag.documents)                   # ["report.pdf"]

answer = rag.ask("When is the workshop closed?")
print(answer.text)
for source in answer.sources:          # where the answer came from
    print(source.file, source.page, round(source.score, 3))
```

Note that `documents` is a property, so write it without brackets.

More things you can do:

```python
for piece in rag.stream("Summarize the main finding."):   # text arrives piece by piece
    print(piece, end="")

hits = rag.search("workshop", k=3)     # search only, no language model
print(hits[0].text)

rag.ask("What is on page 2?", files="report.pdf")   # ask about one document
rag.remove("report.pdf")
```

## Easy settings

The defaults work without any setup. To change something, set it when you start or at any time later:

```python
from chatboxrag import ChatboxRAG, RAGConfig

rag = ChatboxRAG(config=RAGConfig(chunk_size=500, chunk_overlap=50, top_k=5))
rag.configure(top_k=3)             # change later; invalid values change nothing
rag.show_config()                  # see all settings, changed ones marked with *

rec = rag.recommend()              # rule-based advice for your models and text
print(rec.explain())
rag.configure(**rec.settings)      # apply it
```

| Setting | Default | What it does |
|---|---|---|
| `chunk_size` / `chunk_overlap` | 800 / 80 | Size of the text pieces that are searched |
| `top_k` | 4 | How many pieces the model reads |
| `temperature` | 0 | Higher gives more varied answers |
| `max_tokens` | 256 | Longest answer |
| `num_ctx` | 4096 | Context window of the model |
| `chunking` | `recursive` | Also `paragraph`, `paragraph_group`, `parent_child` |

If you change a chunking setting or the embedding model after adding documents, call `rag.reindex()` to rebuild the index. ChatboxRAG warns you when this is needed.

## Choose a model

You can use any chat model that runs in your local Ollama, written as `ollama:<name>`. Cloud models (`-cloud` tags) are refused.

The default `qwen2:0.5b` is small so you can try the library quickly. It is **demo quality** and can give wrong answers.

**Recommended for real use: `qwen2.5:3b`, or `qwen2.5:7b` if you have a GPU or a fast computer.**

```bash
ollama pull qwen2.5:3b             # or qwen2.5:7b
```

```python
rag = ChatboxRAG(llm="ollama:qwen2.5:3b")
```

### Chat models

| Model | Download (about) | Good for |
|---|---|---|
| `qwen2:0.5b` (default) | 350 MB | Trying the library |
| `qwen2.5:1.5b` | 1 GB | A computer without a GPU |
| `llama3.2:3b` | 2 GB | A computer without a GPU (slower) |
| `qwen2.5:3b` | 2 GB | A computer without a GPU (slower) |
| `qwen2.5:7b` | 4.7 GB | A GPU or a fast computer |
| `llama3.1:8b` | 4.9 GB | A GPU or a fast computer |

Only `qwen2:0.5b` has been tested with ChatboxRAG; the others are suggestions. Larger models need more memory.

### Embedding models

These search your documents. ChatboxRAG knows these:

| Model | Note |
|---|---|
| `nomic-embed-text` (default) | The tested one |
| `bge-m3` | Longer input; worth trying for languages other than English |
| `mxbai-embed-large` | Input limit of 512 tokens |
| `all-minilm` | Very small; input limit of 256 tokens |
| `qwen3-embedding` | Very long input |

For a model with a small input limit, you may need a smaller `chunk_size`.

### Use another model

Pull it first, because ChatboxRAG never downloads models:

```bash
ollama pull qwen2.5:1.5b           # Docker: docker exec ollama ollama pull qwen2.5:1.5b
```

```python
rag = ChatboxRAG(llm="ollama:qwen2.5:1.5b")
rag = ChatboxRAG(embeddings="ollama:bge-m3")    # pull it first too
```

If you change the embedding model after adding documents, call `rag.reindex()`.

## Prompt rules

Tell the model how to answer, in plain sentences:

```python
rag.add_prompt("Answer in one short sentence.")
rag.add_preset("strict")
print(rag.list_prompts())              # numbered from 1
rag.remove_prompt(1)
print(rag.preview_prompt("What is the deadline?"))   # the exact prompt, without calling the model

rag.ask("What is the deadline?", prompts="Answer in French.")   # this call only
rag.clear_prompts()
```

### Presets

| Preset | Rules it adds |
|---|---|
| `strict` | 1. `Answer only from the context; do not use outside knowledge.`<br>2. `If the context does not contain the answer, reply exactly: I don't know based on the document.` |
| `concise` | `Keep the answer short: one to three sentences.` |
| `same_language` | `Answer in the same language as the question.` |
| `quote_first` | `First quote the sentence from the context that supports the answer, then give the answer.` |
| `extract` | `Reply only with the requested value (a name, number or date), with no extra words.` |

Add one with `add_preset(name)`, or use it for a single call:

```python
from chatboxrag import PROMPT_PRESETS

rag.ask("When is the deadline?", prompts=PROMPT_PRESETS["extract"])
```

Do not combine `extract` with `quote_first`. A rule is a request, and a small model may not follow it. For full control, `set_prompt_template()` accepts your own template with `{context}` and `{question}`.

## Save and share

```python
rag.save("my-index")                               # a folder, for yourself
rag = ChatboxRAG.load("my-index")                  # no need to index again

rag.export("papers.rag", files="report.pdf")       # one file, to share
other = ChatboxRAG()
other.import_file("papers.rag")
```

`inspect_index("papers.rag")` shows what is inside without loading it:

```python
from chatboxrag import inspect_index

print(inspect_index("papers.rag"))
```

Saved folders and `.rag` files can carry prompt rules and settings, which change how the model answers. Only load or import files you trust.

## Privacy and safety

- With the defaults, nothing leaves your machine. Cloud models are refused.
- If you set `base_url` to another computer, your text and questions are sent there. The address is never saved in a file.
- Text inside a PDF goes to the model and can influence its answer.
- Index files use no pickle and are checked when read. Checksums detect damage, but the files are not signed.

## Limitations

- **No OCR.** Scanned PDFs without a text layer cannot be read, and pages without text are skipped.
- **No chat history.** Each question is answered on its own.
- **Answer quality depends on the model.** The default one is only for trying it out.

## Troubleshooting

| Problem | What to do |
|---|---|
| `OllamaUnreachableError`, or `check().ok` is `False` | Start Ollama (the app, `ollama serve`, or `docker start ollama`) and check `ollama list` |
| `ModelNotInstalledError` | Run `ollama pull <model>` |
| A warning to run `reindex()` | Call `rag.reindex()` |
| `EmptyPDFError` | The PDF is a scan; run it through an OCR tool first |
| `EncryptedPDFError` | Remove the PDF password first |
| `EmbeddingMismatchError` | Use the same embedding model, or `import_file(..., reembed=True)` |
| `pip install` fails while building | Upgrade pip and keep `--prefer-binary` |

## Built with

| Tool | Used for |
|---|---|
| [Ollama](https://ollama.com) | Runs the language and embedding models on your computer |
| [LangChain](https://python.langchain.com) (`langchain-core`, `langchain-ollama`, `langchain-text-splitters`) | Model interfaces and text splitting |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | The question flow: retrieve, then answer or say nothing was found |
| [Chroma](https://www.trychroma.com) | The search index (vector database) |
| [pypdf](https://pypdf.readthedocs.io) | Reads text from PDF files |
| [NumPy](https://numpy.org) | Handles the vectors in saved indexes |
| [HTTPX](https://www.python-httpx.org) | Connection to the Ollama server |

`pip` installs the Python packages for you. Ollama and the models are installed separately (see [Before you install](#before-you-install)).

## Development

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --prefer-binary -e ".[dev]"
ruff check . && ruff format --check .
mypy src
python -m build
```

More: [changelog](https://github.com/ridhotr27/chatboxrag/blob/main/CHANGELOG.md), [releasing](https://github.com/ridhotr27/chatboxrag/blob/main/RELEASING.md).

## License

MIT. See [LICENSE](https://github.com/ridhotr27/chatboxrag/blob/main/LICENSE).
