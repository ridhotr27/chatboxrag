# ChatboxRAG

Ask questions about your PDF files with a language model on your own computer. Ready to use in a few lines, easy to configure, and with the default setup nothing leaves your machine.

- **Ready to use:** add a PDF, ask a question, get an answer and the pages it came from.
- **Easy to configure:** change any setting in one line, and see all of them with `show_config()`.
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
ollama pull qwen2.5:7b            # answers questions (4.7 GB)
ollama pull nomic-embed-text      # searches your documents (274 MB)
ollama list                       # both should be listed
```

`qwen2.5:7b` needs about 5 to 6 GB of free memory (RAM, or video memory on a GPU; this is an estimate). On a computer with a 12 GB GPU, the middle answer took 1.4 s and the slowest 7.5 s in our test. Without a GPU it is much slower; we did not measure how much. On a small computer, or one without a GPU, use a smaller model such as `qwen2.5:3b`, with `ChatboxRAG(llm="ollama:qwen2.5:3b")` (see [Choose a model](#choose-a-model)).

### Using Docker instead

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/), start it, then:

```bash
docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
docker exec ollama ollama pull qwen2.5:7b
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

The outputs below are real, from a small sample PDF with the default models. Yours will differ with your document.

### Check the setup

```python
from chatboxrag import ChatboxRAG

rag = ChatboxRAG()
status = rag.check()
print(status.ok)
print(status)
```

```text
True
Ollama at http://127.0.0.1:11434: reachable
LLM qwen2.5:7b: installed, 7.6B, medium
Embeddings nomic-embed-text: installed, 137M
```

### Add a PDF

```python
print(rag.add("report.pdf", progress=True))   # one file, a list of files, or a folder
print(rag.documents)                          # a property, so no brackets
print(rag.document_info())
```

`documents` is a property; `document_info()` is a method.

```text
report.pdf: skipped 1 page(s) without text
embedding 0/3 chunks (0%)
embedding 3/3 chunks (100%)
[AddResult(file='report.pdf', status='added', n_chunks=3, indexed_as='report.pdf')]
['report.pdf']
[DocumentSummary(file='report.pdf', n_pages=3, n_chunks=3, n_parents=0)]
```

### Ask a question

```python
answer = rag.ask("How many books may each member borrow?")
print(answer.text)
for source in answer.sources:          # where the answer came from, best first
    print(source.file, source.page, round(source.score, 3))
```

```text
Each member may borrow up to five books at a time.
report.pdf 2 0.808
report.pdf 1 0.655
report.pdf 4 0.651
```

### Stream the answer

```python
for piece in rag.stream("How long are books lent to members?"):   # text arrives piece by piece
    print(piece, end="")
```

```text
Books are lent to members for three weeks.
```

### Search without the language model

```python
hits = rag.search("late returns", k=3)
print(hits[0].text)
```

```text
Each member may borrow up to five books at a time.
Late returns cost two acorns per day.
```

### One document only, or remove it

```python
rag.ask("When does the library open?", files="report.pdf")
print(rag.remove("report.pdf"))        # True if it was in the index
```

```text
True
```

## Easy settings

The defaults work without any setup. To change something, set it when you start or at any time later:

```python
from chatboxrag import ChatboxRAG, RAGConfig

rag = ChatboxRAG(config=RAGConfig(chunk_size=800, top_k=12))
rag.add("report.pdf")
rag.show_config()
```

`show_config()` prints every setting and the state of your index:

```text
ChatboxRAG settings  (* = differs from the default for this method)

Chunking
  chunking           recursive
  chunk_size         800
  chunk_overlap      80
  join_pages         False
  min_chunk_chars    200  (not used by this method)
  group_size         2  (not used by this method)
  overlap_paragraphs 0  (not used by this method)
  overlap_sentences  1  (not used by this method)
  child_size         300  (not used by this method)
  child_overlap      30  (not used by this method)
  parent_chunking    'recursive'  (not used by this method)

Retrieval
  top_k              12
  min_score          off

Models
  llm                ollama:qwen2.5:7b
  embeddings         ollama:nomic-embed-text
  llm_size_class     'medium'  (estimated from the name unless set)
  temperature        0.0
  num_ctx            6144
  max_tokens         256
  seed               None
  keep_alive         1800
  base_url           http://127.0.0.1:11434

Prompt
  rules: 0, template: built-in

Index
  documents: 1, chunks: 3, parents: 0, pages kept: 3
  built with: chunking='recursive' chunk_size=800 chunk_overlap=80 join_pages=False embeddings=ollama:nomic-embed-text
  status: up to date
```

`get_config()` returns the same values as a dictionary:

```python
print(rag.get_config()["top_k"])
```

```text
12
```

Change a setting at any time. Invalid values change nothing:

```python
print(rag.configure(top_k=3))
```

```text
ConfigChange(changed={'top_k': (12, 3)}, needs_reindex=False)
```

| Setting | Default | What it does |
|---|---|---|
| `chunk_size` / `chunk_overlap` | 800 / 80 | Size of the text pieces that are searched |
| `top_k` | 12 | How many pieces the model reads |
| `temperature` | 0 | Higher gives more varied answers |
| `max_tokens` | 256 | Longest answer |
| `num_ctx` | 6144 | Context window of the model |
| `chunking` | `recursive` | Also `paragraph`, `paragraph_group`, `page`, `parent_child` |

`chunking="page"` makes one chunk per page. A page longer than `chunk_size` is split inside the page, and pages are never joined. Its own defaults are `chunk_size` 3600 and `top_k` 3; `parent_child` with `parent_chunking="page"` has the same, and other `parent_child` setups use `top_k` 4. Raise `num_ctx` before you raise them.

### Rebuild the index

If you change a chunking setting or the embedding model after adding documents, the index is out of date. `show_config()` then ends with:

```text
  status: STALE. Built with chunk_size=800 chunk_overlap=80; now set to chunk_size=500 chunk_overlap=50. Run reindex().
```

```python
rag.configure(chunk_size=500)
print(rag.needs_reindex)
print(rag.reindex(progress=True))
```

```text
True
embedding 0/3 chunks (0%)
embedding 3/3 chunks (100%)
[DocumentSummary(file='report.pdf', n_pages=3, n_chunks=3, n_parents=0)]
```

### Get advice with `recommend()`

`recommend()` suggests settings for your models, your documents and your computer. It never calls or loads a model.

```python
advice = rag.recommend("analytical")  # or "factual", the default
print(advice.explain())
```

For example, with history on, 14 PDFs and one table:

```text
Recommendation (rule-based, unverified)
Settings
  chunk_size = 3200  (in use: 800)
  top_k = 3  (in use: 12)
  chunk_overlap = 320  (in use: 80)
  - analytical questions: about 800 tokens per chunk
  ...
Documents
  - 208 pages with text in 14 documents, 0 without text; page length: median 3594, 90% up to 4653 characters
  - language: English 99%, Indonesian 0%, other 1%
  - paragraphs: blank lines on 0% of the pages, so the borders are guesses from line lengths (reliable from 80%)
  ...
  - dry run, recursive (800): 1079 chunks, 91% of 100 to 1000 tokens
  - dry run, page (3600): 311 chunks, 88% of 100 to 1000 tokens
  ...
  - keep recursive: it does not depend on paragraph borders
  - 94% of the pages fit the embedding model: chunking="page", or "parent_child" with parent_chunking="page", are options to test
  - confirm with compare() on a few of your own questions
Model
  - ollama:qwen2.5:7b should fit: 34 GB RAM, 12 CPU cores, model 7.6B; advised for this RAM: up to about 14B (rule-based, unverified; GPU use unknown)
Embedding
  - ollama:nomic-embed-text fits: the text is 99% English, chunks have up to 267 tokens, its limit is 2048
  ...
History
  - history_turns 3 fits: about 423 tokens per turn (assumed), 2538 tokens free = num_ctx 6144 - 150 prompt - 256 answer - 3200 for 3 chunks
Tables
  - table sales: status looks like a code (whole numbers or text of at most 3 characters, 10 or fewer different values): say what each code means with describe_table('sales', columns={...})
  - table sales: the name disc_pct is hard to understand: describe it in the same way
Routing
  - when the rules are unsure, the chat model chooses between documents and tables (model 7.6B, more than 1B)
Warnings
  - min_score is not recommended yet (no universal value); use search() to see scores
Apply with: configure(**recommendation.settings); then reindex() if needed.
```

**"Rule-based, unverified"** means that the numbers come from fixed rules, not from tests on your documents. Use them as a starting point and check them with `evaluate()` or `compare()`.

**Documents** shows numbers about your PDFs, never their text. The dry run cuts the stored text with each chunking method, without embedding it. It counts the chunks, how many have a sensible size and, when the paragraphs are reliable, how many paragraphs stay in one piece. Many PDFs have no blank lines between paragraphs. Then the paragraph methods are not scored, because the borders are only guesses.

**Embedding** names another embedding model when your text is not English or is too long for the one in use, and prefers models you have installed. It knows English and Indonesian; everything else is "other".

"GPU use unknown" means that the chat model is not loaded at the moment. Ask a question first, and `recommend()` can see whether Ollama runs it on the GPU.

To explain the columns of a table (this also works for a table you already added):

```python
rag.describe_table("sales", description="Orders per shop", columns={"status": "1 open, 2 paid, 3 sent"})
rag.describe_document("report.pdf", "Annual report 2024 of the shop")
```

The model reads the column meanings when it writes the SQL, and both descriptions when it chooses between documents and tables. Columns you do not name keep their meaning, and `None` removes one. Nothing is imported or embedded again; call `save()` to keep the change in a saved index.

To apply the advice in one call:

```python
advice = rag.recommend("analytical", apply=True)
print(advice.applied)
print(advice.skipped)
```

- Only settings that you did not set yourself are changed. `skipped` lists the others, with your values.
- The models and the chunking method are never changed. The hints about documents, embedding models, model size, `num_ctx`, `rewrite_followups` and table columns are never applied.
- `reindex()` is never run for you. If the index is out of date, `explain()` says so.
- Calling it again may replace values that it applied before.

### Test embedding models on your own documents (experimental)

`recommend()` only uses rules. To see which installed embedding model finds your text best, without writing any questions:

```python
advice = rag.recommend(test_embeddings=True, progress=True)
print(advice.explain())
```

- **What it does:**
  - Your chat model writes one question for each of 30 passages of your documents.
  - Each embedding model then searches the same small index of about 530 chunks (those passages plus 500 others) for them.
  - The score counts how often a question finds its own passage: first (hit@1) or among the first `top_k` (hit@k).
- **When to use it:**
  - before you change the embedding model;
  - when your documents are not in English;
  - after `recommend()` names another embedding model.
- **Which models:** the one in use, plus up to 3 installed ones that `recommend()` would name. Choose others with `candidates=["ollama:bge-m3"]`. Only installed models are used; nothing is downloaded.
- **How long it takes:** a few minutes on a GPU, several times longer on a CPU. `progress=True` shows an estimate before it starts.
- **What it changes:** nothing. Your index, settings and models stay as they are, also with `apply=True`.
- **What it needs:** a chat model of about 7B. A tiny model is refused, because its questions would be poor.

This test is experimental. The questions come from the passages themselves, so they are easier than real questions, and the test makes differences between models look bigger than they are: gaps of up to about 10% of the questions are shown as "close". Use the ranking, not the numbers, and confirm a change with `compare()` on a few real questions. For example:

```text
Embedding test (experimental; synthetic questions: use the ranking, not the absolute numbers)
  - 28 questions written by ollama:qwen2.5:7b from 30 passages; 2 dropped (1 refusal, 1 copied); word overlap with the passage 38% on average
  - each model searched 530 chunks: the 30 passages and 500 others (chunking recursive, chunk_size 800)
  1. ollama:bge-m3: hit@1 22 of 28, hit@12 27 of 28, 31 s
  2. ollama:nomic-embed-text (in use): hit@1 21 of 28, hit@12 27 of 28, 9 s; close to 1
  3. ollama:qwen3-embedding:0.6b: hit@1 17 of 28, hit@12 26 of 28, 34 s
  - ranked by hit@k, then hit@1, then time; gaps of up to 3 questions (about 10%) are close, because this test exaggerates differences
  - confirm with compare() on a few real questions before changing; a new embedding model needs reindex()
```

`explain()` never shows your text or the questions; `advice.embedding_test.questions` lists the questions with their file and page.

## Choosing settings

The defaults are tuned for a quick start. We tested a few settings on 59 research papers ([pdfQA](https://huggingface.co/datasets/pdfqa/pdfQA-Benchmark), AI and language-processing papers) with the answer model `qwen2.5:7b`:

These are the five settings with the most correct answers, with the default search for comparison:

| Embedding model, chunking, `top_k` | Search correct | Answer correct | "I don't know" correct | Time per answer | Indexing per page |
|---|---|---|---|---|---|
| 1. `qwen3-embedding:4b`, recursive 1200, 12 * | 84% | 45% | 7 of 9 | 25.2 s | 1.08 s |
| 2. `qwen3-embedding:4b` with query instruction, recursive 800, 8 ** | 71% | 41% | 7 of 9 | 5.6 s | 1.16 s |
| 3. `bge-m3`, recursive 800, 12 * | 81% | 40% | 6 of 9 | 9.1 s | 0.29 s |
| 4. `bge-m3`, recursive 800, 8 | 69% | 38% | 6 of 9 | 5.6 s | 0.29 s |
| 5. `bge-m3`, `parent_child`, 8 | 69% | 31% | 8 of 9 | 5.4 s | 0.60 s |
| Old default: `nomic-embed-text`, recursive 800, 4 | 34% | 24% | 7 of 9 | 1.4 s | 0.11 s |

\* Run with `num_ctx=8192`; the others used `num_ctx=4096`, the old default.
\*\* The test added the instruction with a custom embeddings object. ChatboxRAG now sends it itself for `qwen3-embedding`; number 1 was measured without it.

- **Search correct:** a retrieved chunk holds the text that proves the answer (58 questions).
- **Answer correct:** the answer has all the key facts and nothing that contradicts them (the same 58 questions).
- **"I don't know" correct:** the model says it does not know when the document has no answer (9 questions).
- **Time per answer:** the middle value, on an AMD RX 6700 XT (12 GB).

We suggest number 4: compared with `qwen3-embedding`, `bge-m3` is a smaller download and indexes much faster, and number 4 answers faster than numbers 1 and 3. Run `ollama pull bge-m3` (1.2 GB) and use:

```python
from chatboxrag import ChatboxRAG, RAGConfig

rag = ChatboxRAG(llm="ollama:qwen2.5:7b", embeddings="ollama:bge-m3", config=RAGConfig(top_k=8))
rag.add("report.pdf")
```

Compared with the old default, answers take longer, indexing is about 2.6x slower, and in this test the model guessed more often when the document had no answer.

**The default is now `top_k` 12** with `nomic-embed-text` and recursive 800. In a second test on the same papers it raised search correct from 34% to 71% (20 to 41 of 58), more than any page-based chunking we tried. On 33 questions the answers went from 4 to 13 correct by our hand check, or from 4 to 5 by the model that judged them, which rejected many right answers. Answers take longer: about 6 s instead of 2 s. To keep the old speed, set `top_k=4`; nothing needs to be indexed again.

Each question was searched within its own paper, as with `rag.ask(question, files="report.pdf")`. Searching all 59 papers at once found the right text much less often. This is one small test on one kind of document, so check the settings with your own questions.

## Test with your own questions

The best settings depend on your documents. Write some questions with their correct answers, and ChatboxRAG tells you how often search finds the answer and, if you ask it to, how often the model answers correctly.

### Write the questions

Use a CSV file (you can write it in Excel) or a JSON file with these columns:

| Column | Required | Meaning |
|---|---|---|
| `question` | yes | The question |
| `answer` | yes | The correct answer. Leave it empty (`null` in JSON) when the documents do not contain the answer: then "I don't know" is the right reply |
| `file` | no | Only search this file |
| `page` | no | The page the answer is on |

```csv
question,answer,file,page
How big is the dataset?,"903,019 references",,
Which metric is used?,F1 score,paper.pdf,6
Who is the CEO of Nvidia?,,,
```

A Python list of dicts with the same names works too. About 20 to 30 questions give a useful first picture.

### Check search, then the answers

```python
from chatboxrag import ChatboxRAG, RAGConfig

rag = ChatboxRAG(llm="ollama:qwen2.5:7b")
rag.add("paper.pdf")

report = rag.evaluate("questions.csv")                # search only: fast, no answering model
report = rag.evaluate("questions.csv", answers=True)  # also asks each question (slower)
print(report)
```

You get three yes/no results, each with its count, plus the times:

| Result | Counted on | Yes when |
|---|---|---|
| Search correct | questions with an answer | a chunk that search returned holds the correct answer |
| Answer correct | questions with an answer | the reply has every key fact of the correct answer and nothing that contradicts it. Extra details are fine; a missing list item or "I don't know" is not correct |
| "I don't know" correct | questions without an answer | the reply says it does not know instead of making something up |

With `answers=True` the report also says why answers failed: search did not find the answer (try other settings), search found it but the answer was wrong (try a stronger model), or the model said "I don't know" when it should have answered. It lists each failed question with what search returned and what the model replied.

### Compare settings

```python
config1 = RAGConfig()                                       # your current settings
config2 = RAGConfig(top_k=8)
config3 = RAGConfig(embeddings="ollama:bge-m3", top_k=8)

result = rag.compare("questions.csv", configs=[config1, config2, config3], progress=True)
print(result)
rag.reindex(**result.best)   # apply the winner yourself
```

`compare()` builds a separate index for each config from the stored page text and never changes your own index. Configs that differ only in `top_k`, `min_score` or `llm` share one index. Building an index with another embedding model takes as long as adding the documents again, so `progress=True` shows the plan and the time left. `answers=True` works here too.

### Limits of the evaluation

- **The answer check is approximate.** Easy cases are decided by simple rules: a reply that says it does not know, a yes/no answer, or a short answer (up to 4 words) found word for word in the reply. A second model, the judge, decides the rest. On 406 answers that we scored by hand (59 research papers, `qwen2.5:7b` as judge), the whole check agreed with us on 81% of them (330). The simple rules decided 158 of them and agreed on 143 (90%), but the judge agreed on only 75% of the 248 it decided. The judge is mostly too strict: it marks good answers wrong for adding details or using other words. Read the judge's reason for each failed answer in the report before you trust the number.
- **Choose the judge.** By default the chat model judges. A very small model such as `qwen2:0.5b` is refused; the default `qwen2.5:7b` is accepted. You can pass `judge_llm="ollama:<model>"` to use another model of about 7B or more. A different model than the one that answers is fairer.
- **"Search correct" looks for the answer's words.** If the document says the same thing in other words ("about 900k" for "903,019"), search counts as not correct even when it found the right text. A yes/no answer never appears in the text, so give such questions a `page`, or expect search correct to be low for them. With `page`, a chunk from that page must also be among the results.
- **"I don't know" is found by phrases** such as "not mentioned" or "does not contain" in the first sentence of the reply. In the same test it counted 50 refusals on the 63 questions without an answer, where we counted 49 by hand. It can also be too strict: a correct answer that starts with "it is not explicitly stated, but ..." counts as "I don't know" (12 of the 406 answers).
- **Few questions give rough numbers.** With 20 questions each one is 5% of the score, so a gap of 1 or 2 questions between two settings may be chance. The report says so.
- **Times include loading models.** The first index built with an embedding model also loads it, so it looks slower.
- **A long `compare()` cannot be resumed yet.** If you stop it, start it again.

## Choose a model

You can use any chat model that runs in your local Ollama, written as `ollama:<name>`. Cloud models (`-cloud` tags) are refused.

The default is `qwen2.5:7b`. It is a 4.7 GB download and needs about 5 to 6 GB of free memory (an estimate); see [the numbers above](#3-the-two-models).

**On a small computer, or one without a GPU, choose a smaller model** such as `qwen2.5:3b`. Answers come faster but are worse. `qwen2:0.5b`, the default of version 0.1, is **demo quality** and gives wrong answers often (8 to 13 of 40 test questions right); use it only for a first quick try.

```bash
ollama pull qwen2.5:3b
```

```python
rag = ChatboxRAG(llm="ollama:qwen2.5:3b")
```

### Chat models

| Model | Download (about) | Good for |
|---|---|---|
| `qwen2:0.5b` | 350 MB | A first quick try only (demo quality) |
| `qwen2.5:1.5b` | 1 GB | A computer without a GPU |
| `llama3.2:3b` | 2 GB | A computer without a GPU (slower) |
| `qwen2.5:3b` | 2 GB | A computer without a GPU (slower) |
| `qwen2.5:7b` (default) | 4.7 GB | A GPU or a fast computer |
| `qwen3.5:9b` | 6.6 GB | A GPU; a thinking model, see below |
| `llama3.1:8b` | 4.9 GB | A GPU or a fast computer |

`qwen2:0.5b`, `qwen2.5:7b` and `qwen3.5:9b` have been tested with ChatboxRAG; the others are suggestions. Larger models need more memory.

**Thinking models:** ChatboxRAG turns thinking off for models given by name, such as `llm="ollama:qwen3.5:9b"`. With thinking on, the model used all of `max_tokens` on thinking and every answer was empty. If you pass your own `ChatOllama` object, set `reasoning=False` yourself. An empty answer gives a warning.

`qwen3.5:9b` answered about as well as `qwen2.5:7b` and was slower (6.1 s against 4.0 s per answer, with `top_k=8`).

### Embedding models

These search your documents. ChatboxRAG knows these:

| Model | Note |
|---|---|
| `nomic-embed-text` (default) | Tested; small (274 MB) and the fastest to index |
| `bge-m3` | Tested; **recommended for better answers** (1.2 GB, longer input) |
| `mxbai-embed-large` | Input limit of 512 tokens |
| `all-minilm` | Very small; input limit of 256 tokens |
| `qwen3-embedding` | Tested (`4b`, 2.5 GB); about 10x slower to index than `nomic-embed-text` |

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
print(rag.list_prompts())
```

```text
{1: 'Answer in one short sentence.', 2: 'Answer only from the context; do not use outside knowledge.', 3: "If the context does not contain the answer, reply exactly: I don't know based on the document."}
```

```python
rag.remove_prompt(1)                   # by number
print(rag.preview_prompt("What is the deadline?"))   # the exact prompt, without calling the model
```

```text
Use only the context below. If the answer is not there, say you don't know.

Also follow these rules:
1. Answer only from the context; do not use outside knowledge.
2. If the context does not contain the answer, reply exactly: I don't know based on the document.

<context>
The Acorn Library is a fictional place used for testing.
It opens at nine in the morning and lends books to members for three weeks.

Each member may borrow up to five books at a time.
Late returns cost two acorns per day.

The reading room has twelve chairs and one very old globe.
Quiet is requested after noon.
</context>

Question: What is the deadline?
Answer:
```

```python
rag.ask("What is the deadline?", prompts="Answer in French.")   # this call only
rag.clear_prompts()                    # remove all stored rules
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
print(other.import_file("papers.rag"))
```

```text
[AddResult(file='report.pdf', status='added', n_chunks=3, indexed_as='report.pdf')]
```

`save()` and `export()` print nothing. `inspect_index()` shows what is inside a file without loading it:

```python
from chatboxrag import inspect_index

print(inspect_index("papers.rag"))
```

```text
.rag export: papers.rag
  format 1, written by chatboxrag 0.1.0rc1 on 2026-12-10T15:51:08+00:00
  size on disk: 10,191 bytes
  embedding model: ollama:nomic-embed-text (768 numbers per vector)
  built with chunking=recursive chunk_size=500 chunk_overlap=50 join_pages=False
  1 document(s), 3 pages, 3 chunks
    - report.pdf  d9ec519ae6ad  3/4 pages, 3 chunks
  prompt rules: not included
  settings: not included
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
- **Answer quality depends on the model.** With the default `qwen2.5:7b`, the default settings gave a fully correct answer to 24% of the questions in our test on research papers (see [Choosing settings](#choosing-settings)). Smaller models are worse. Check with your own questions.
- **Many indexes in one process.** Chroma 1.5 can lose an in-memory index when a process creates many of them (for example many `reindex()` or `compare()` calls): search then returns wrong results without an error. ChatboxRAG works around this by enlarging Chroma's index cache. If it cannot (a newer Chroma, or your program used Chroma's in-memory client before ChatboxRAG), it warns: then use one `ChatboxRAG` object and restart the process now and then. Please [report](https://github.com/ridhotr27/chatboxrag/issues) wrong search results.
- **Choosing between documents and tables can go wrong** (tables come with version 0.2.0, not released yet). With `source="auto"`, rules choose first, and the chat model decides when they are unsure. On 45 test questions about one small example, this chose the right source for 43 with `qwen2.5:7b`, at about 0.13 seconds per call to the model (measured on one computer). The rules without the model got 40 right. `Answer.route` shows the choice; `source="documents"` or `source="table"` makes it yourself.
- **`evaluate()` and `compare()` give rough numbers.** The answer check is approximate and search correct looks for the answer's words; see [Limits of the evaluation](#limits-of-the-evaluation).

## Troubleshooting

| Problem | What to do |
|---|---|
| `OllamaUnreachableError`, or `check().ok` is `False` | Start Ollama (the app, `ollama serve`, or `docker start ollama`) and check `ollama list` |
| `ModelNotInstalledError` | Run `ollama pull <model>` |
| A warning to run `reindex()` | Call `rag.reindex()` |
| `EmptyPDFError` | The PDF is a scan; run it through an OCR tool first |
| `EncryptedPDFError` | The PDF needs a password to open. Save a copy without the password first |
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
