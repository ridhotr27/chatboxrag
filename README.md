# ChatboxRAG

> Work in progress. Not usable yet.

A Python library for asking questions about your PDF files. It uses a local LLM through [Ollama](https://ollama.com) and retrieval-augmented generation (RAG). With a local Ollama server (the default), nothing leaves your machine. If you point it at a server elsewhere, your document text and questions are sent there.

The design is in [docs/SPEC.md](docs/SPEC.md).

## Development

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --prefer-binary -e ".[dev]"
pytest                          # unit tests (fake models only)
pytest -m ollama                # integration tests, need a running Ollama
ruff check . && ruff format --check .
mypy src
python -m build
```

### Smoke test

Runs the pipeline against a real Ollama and prints the retrieval scores.

```bash
ollama pull qwen2:0.5b && ollama pull nomic-embed-text
pytest -m ollama -s
SMOKE_PDF=/path/to/your.pdf SMOKE_QUESTIONS=/path/to/questions.txt pytest -m ollama -s
```

`SMOKE_PDF` is optional and prints results for your own file without assertions. `SMOKE_QUESTIONS` (one question per line) is also optional. The output contains text from your document, so keep private files out of the repository.

## License

MIT. See [LICENSE](LICENSE).
