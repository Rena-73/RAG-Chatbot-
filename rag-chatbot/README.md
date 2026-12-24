# 📄 RAG Chatbot — PDF Question Answering from Scratch

A complete **Retrieval-Augmented Generation** chatbot: upload PDFs, ask questions in
plain English, and get answers that are grounded in the text of *your* documents.

Everything runs **locally**. No OpenAI key, no Anthropic key, no cloud inference.

The point of this project is **transparency**. The retrieval pipeline is written out
by hand — chunking, embedding, vector upserts, cosine search, prompt construction — so
you can read every step instead of trusting a `LangChain` one-liner. There is no
LangChain or LlamaIndex anywhere in the dependency list.

---

## Table of contents

- [What it does](#what-it-does)
- [RAG architecture](#rag-architecture)
- [Technologies used](#technologies-used)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Running Qdrant](#running-qdrant)
- [Running the app](#running-the-app)
- [The complete RAG pipeline, step by step](#the-complete-rag-pipeline-step-by-step)
- [Configuration reference](#configuration-reference)
- [How hallucination is prevented](#how-hallucination-is-prevented)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

---

## What it does

1. You upload one or more PDF files in the sidebar.
2. The app extracts the text page by page, splits it into overlapping chunks, turns
   each chunk into a 384-dimensional vector, and stores those vectors in Qdrant
   together with the chunk's text, filename and page number.
3. You type a question. The question is embedded with the *same* model and Qdrant
   returns the most semantically similar chunks.
4. Those chunks — and nothing else — are pasted into a prompt for a local
   FLAN-T5-small model, which writes the final answer.
5. The UI shows the answer plus the exact source chunks, with **filename, page number
   and cosine similarity score**, and optionally the raw prompt that was sent to
   the LLM.

If the documents don't contain the answer, the bot says so:

> I could not find the answer in the provided documents.

---

## RAG architecture

```
                         ┌──────────── INDEXING (once per upload) ────────────┐

  PDF Upload                    ┌───────────────────┐
  (Streamlit)  ───────────────► │ PDF Text          │   PyMuPDF, page by page
                                │ Extraction        │
                                └─────────┬─────────┘
                                          │  raw text + page numbers
                                          ▼
                                ┌───────────────────┐
                                │ Text Chunking     │   180-word windows,
                                │                   │   40-word overlap
                                └─────────┬─────────┘
                                          │  chunks + {filename, page}
                                          ▼
                                ┌───────────────────┐
                                │ Sentence          │   all-MiniLM-L6-v2
                                │ Transformer       │   → 384 floats per chunk
                                │ Embeddings        │
                                └─────────┬─────────┘
                                          │  vectors + payloads
                                          ▼
                                ┌───────────────────┐
                                │ Vector Database   │   collection "pdf_chunks"
                                │ (Qdrant)          │   size=384, distance=COSINE
                                └─────────┬─────────┘
                                          │
                         └────────────────┼───────────────────────────────────┘
                                          │
                         ┌────────────────┼──── QUERYING (every question) ────┐
                                          │
  User question ──► [same embedding model] ──► query vector
                                          │
                                          ▼
                                ┌───────────────────┐
                                │ Similarity Search │   cosine, top-k
                                │ / Retrieval       │   (+ score threshold)
                                └─────────┬─────────┘
                                          │
                                          ▼
                                ┌───────────────────┐
                                │ Retrieved Context │   [1] chunk… [2] chunk…
                                └─────────┬─────────┘
                                          │
                                          ▼
                                ┌───────────────────┐
                                │ Prompt            │   "answer ONLY from context"
                                └─────────┬─────────┘
                                          │
                                          ▼
                                ┌───────────────────┐
                                │ LLM               │   FLAN-T5-small, local,
                                │                   │   beam search
                                └─────────┬─────────┘
                                          │
                                          ▼
                                    Final Answer  +  cited sources
                         └────────────────────────────────────────────────────┘
```

Two things are worth noticing in that diagram:

- **The same embedding model is used on both sides.** Document vectors and query
  vectors have to live in the same vector space, or the distances are meaningless.
- **The LLM never sees the PDF.** It only ever sees 2–4 retrieved chunks. That is the
  whole idea of RAG: retrieval does the *knowing*, the LLM does the *wording*.

---

## Technologies used

| Layer | Choice | Why |
|---|---|---|
| UI | **Streamlit** | Chat UI, file upload and sidebar controls in pure Python |
| PDF parsing | **PyMuPDF** (`fitz`) | Fast, accurate reading-order text extraction, works on in-memory bytes |
| Chunking | plain Python | Hand-written sliding window, so the logic is visible |
| Embeddings | **Sentence Transformers**, `all-MiniLM-L6-v2` | 384-dim, CPU-friendly (~90 MB), strong quality per byte |
| Vector DB | **Qdrant** | Real vector database with cosine search and JSON payloads; runs embedded *or* in Docker |
| LLM | **FLAN-T5-small** via **Hugging Face Transformers** | 77M params, instruction-tuned, runs on CPU, no API key |

Python 3.10+ required (3.11–3.13 all fine).

---

## Project structure

```
rag-chatbot/
│
├── app.py               # Streamlit UI + glue; no RAG logic of its own
├── document_loader.py   # Step 1-2: PDF → text → overlapping chunks (+ metadata)
├── embeddings.py        # Step 3: text → 384-dim vectors (all-MiniLM-L6-v2)
├── vector_store.py      # Step 4-5: Qdrant collection, upsert, cosine search
├── qa_engine.py         # Step 6-7: prompt building, FLAN-T5, grounding guards
├── requirements.txt
├── README.md
└── data/                # sample PDFs + data/qdrant_storage/ (embedded Qdrant)
```

---

## Installation

```bash
# 1. Get into the project
cd rag-chatbot

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

The first question you ask will download two models from the Hugging Face Hub
(~90 MB for the embedder, ~300 MB for FLAN-T5-small) into `~/.cache/huggingface`.
Every run after that is fully offline.

---

## Running Qdrant

You have two options, and the app supports both — pick one in the sidebar.

### Option A — Local / embedded mode (default, nothing to install)

Qdrant runs **inside the Python process** and persists to `data/qdrant_storage/`.
Just start the app; there is nothing else to do.

> Only one process can hold the embedded database at a time, so don't run two copies
> of the app against the same folder.

### Option B — Qdrant server via Docker (closer to production)

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v "$(pwd)/data/qdrant_docker:/qdrant/storage" \
  qdrant/qdrant
```

On Windows PowerShell:

```powershell
docker run -p 6333:6333 -p 6334:6334 -v "${PWD}/data/qdrant_docker:/qdrant/storage" qdrant/qdrant
```

Then choose **Server (Docker / localhost:6333)** in the sidebar. You can browse the
collection yourself at the Qdrant dashboard: <http://localhost:6333/dashboard>.

---

## Running the app

```bash
streamlit run app.py
```

Streamlit opens <http://localhost:8501>. Then:

1. Pick a **Qdrant mode** (local is fine).
2. **Upload** one or more PDFs and click **Process PDFs**.
3. Watch the chunk counter in *Index status* go up.
4. Ask a question in the chat box at the bottom.
5. Expand **🔍 Retrieved context** to see exactly which chunks were used, and tick
   *Show the raw prompt* if you want to see what FLAN-T5 actually received.

---

## The complete RAG pipeline, step by step

### 1. PDF → text — `document_loader.extract_pages()`

PyMuPDF opens the uploaded bytes directly (`fitz.open(stream=..., filetype="pdf")`),
so nothing is written to disk. We loop over pages and call `page.get_text("text")`,
which gives the page's text in reading order.

Then `clean_text()` repairs the two classic PDF artifacts: hyphens left over from
line-wrapped words (`inter-\nnational` → `international`) and the flood of hard
newlines, which are collapsed to single spaces. Pages with no extractable text
(image-only scans) are skipped, and a PDF where *no* page yields text raises a clear
error instead of silently indexing nothing.

### 2. Text → chunks — `document_loader.chunk_text()`

A sliding window over words:

```
words:  [0 ............ 180]
                [140 ............ 320]
                        [280 ............ 460]
                 └── 40-word overlap ──┘
```

- **Why chunk?** `all-MiniLM-L6-v2` truncates anything past 256 tokens, so a whole
  page would be silently cut off. Smaller chunks also make retrieval sharper: you
  want the one paragraph that answers the question, not forty pages of noise.
- **Why overlap?** So a sentence sitting on a boundary still appears intact in one of
  the two neighbouring chunks.

Chunking happens **per page**, which is what makes the page number attached to each
chunk exactly right. Each chunk becomes a record:

```python
{"text": "...", "filename": "handbook.pdf", "page": 7, "chunk_index": 2}
```

### 3. Chunks → embeddings — `embeddings.Embedder`

Every chunk goes through `sentence-transformers/all-MiniLM-L6-v2` and comes out as
**384 floats** that encode its meaning. Two details matter:

- `normalize_embeddings=True` rescales every vector to length 1. With unit vectors,
  cosine similarity *is* the dot product, which makes Qdrant's cosine search both
  exact and fast.
- Encoding happens in **batches of 32** — one matrix multiplication per batch instead
  of one per chunk.

`embed_query()` uses the same model and the same normalisation. This is not optional:
a query embedded by a different model is not comparable to the stored vectors.

### 4. Embeddings → Qdrant — `vector_store.VectorStore.add_chunks()`

`ensure_collection()` creates the collection `pdf_chunks` on first use with
`size=384, distance=COSINE`, taking the 384 from the model itself
(`embedder.vector_size`) rather than a hard-coded number. On later runs it *validates*
the existing collection and refuses to continue if the dimensions disagree — the
classic "I swapped embedding models and my search went weird" bug, caught early.

Each chunk is upserted as a Qdrant **point**:

| part | contents |
|---|---|
| `id` | a random UUID |
| `vector` | the 384 floats |
| `payload` | `{text, filename, page, chunk_index}` |

The payload is the reason answers can be cited: Qdrant returns the original text
alongside the match, so we never need a second lookup.

### 5. Question → similarity search — `VectorStore.search()`

The question is embedded (step 3 again), then:

```python
client.query_points(collection_name="pdf_chunks", query=query_vector, limit=top_k)
```

Qdrant compares the query vector against every stored chunk vector and returns the
`top_k` closest, each with a **cosine similarity score** between 0 and 1:

- `1.0` — same direction, i.e. the same meaning
- `~0.3+` — usually a genuine topical match for a short question
- `~0.0` — unrelated

This is *semantic* search: a question about "how much annual leave do I get" can match
a chunk that says "employees accrue 20 days of paid vacation", with no shared keywords.

### 6. Retrieved chunks → prompt — `qa_engine.QAEngine.build_prompt()`

The retrieved chunks are numbered and pasted into one template:

```
Answer the question using only the context below. Do not use any outside knowledge
and do not guess. If the context does not contain the answer, say: "I could not find
the answer in the provided documents."

Context: Source 1: <best chunk>

Source 2: <second chunk>

Question: <the user's question>
Answer:
```

`_fit_context()` measures the prompt with the real tokenizer and drops chunks from the
*end* (the least relevant ones) until everything fits in FLAN-T5's 512-token encoder
window. Nothing document-specific is hard-coded anywhere — the template only ever sees
whatever came back from retrieval.

> **The exact wording matters more than you'd expect with a 77M model.** Two findings
> from actually testing this prompt, both preserved as comments in
> [qa_engine.py](qa_engine.py):
>
> - Labelling chunks `[1]`, `[2]` made the model answer with the literal string
>   `"[2]"` — it copied the nearest label instead of the content. Renaming them to
>   `Source 1:` fixed every question immediately.
> - A longer, multi-line instruction block produced *worse* answers (`"(3)."`,
>   `"b)."`) than the compact one-line version above.
>
> Same retrieval, same chunks, same model — only the prompt format changed, and
> accuracy went from 0/6 to 6/6 on the test questions.

### 7. Prompt → FLAN-T5 → answer — `QAEngine.generate()`

`google/flan-t5-small` runs locally through Hugging Face Transformers with **beam
search** (`num_beams=4`) and no sampling, so answers are deterministic: the same
question over the same documents gives the same answer. Output is decoded, validated
(step below), and returned to the UI along with the source chunks.

---

## Configuration reference

Every knob, and where it lives:

| Setting | Default | Where |
|---|---|---|
| Chunk size | 180 words | `document_loader.CHUNK_SIZE_WORDS` |
| Chunk overlap | 40 words | `document_loader.CHUNK_OVERLAP_WORDS` |
| Embedding model | `all-MiniLM-L6-v2` | `embeddings.EMBEDDING_MODEL_NAME` |
| Collection name | `pdf_chunks` | `vector_store.COLLECTION_NAME` |
| Embedded DB path | `data/qdrant_storage` | `vector_store.LOCAL_QDRANT_PATH` |
| Server URL | `http://localhost:6333` | sidebar, or `vector_store.DEFAULT_SERVER_URL` |
| top-k | 4 | sidebar slider |
| Score threshold | 0.25 | sidebar slider |
| LLM | `google/flan-t5-small` | `qa_engine.LLM_MODEL_NAME` |

---

## How hallucination is prevented

Four independent guards, from cheapest to most expensive:

1. **Nothing indexed** → the app tells you to upload a PDF and never calls the LLM.
2. **Score threshold** → if even the best chunk scores below `0.25` cosine, the
   question is off-topic for these documents and we return the refusal message
   *without* calling the LLM. A model given irrelevant context will invent an answer,
   so the safest move is not to ask. The low-scoring chunks are still displayed, so
   you can see *why* it refused.
3. **The prompt itself** → "ONLY the information in the context", "do not guess", plus
   the exact refusal sentence to use. The context block is the model's entire world;
   no chat history and no outside facts are included.
4. **Output validation** (`_validate`) → a 77M-parameter model sometimes returns an
   empty string, bare punctuation, or its own paraphrase of "I don't know". All of
   those are normalised to the exact required sentence.

And for auditing: the UI shows every retrieved chunk with its filename, page and
score, and can show the verbatim prompt. If an answer looks wrong, you can see
immediately whether retrieval or generation was at fault.

---

## Troubleshooting

**"Storage folder data/qdrant_storage is already accessed by another instance"**
Embedded Qdrant allows one process at a time. Close the other Streamlit tab/process,
or switch to Server mode.

**"Could not connect to Qdrant in 'server' mode"**
The container isn't running. `docker run -p 6333:6333 qdrant/qdrant`, then check
<http://localhost:6333/dashboard>.

**"Collection … stores N-dim vectors but the embedding model produces 384-dim"**
You changed embedding models. Click **🗑️ Reset index**, or use a new collection name.

**"No text could be extracted from …"**
The PDF is a scan of images. This project does not do OCR; run the file through an
OCR tool (e.g. OCRmyPDF) first.

**Answers are very short.** That's FLAN-T5-small being 77M parameters. Retrieval is
doing its job — check the retrieved context. For fuller prose, set
`LLM_MODEL_NAME = "google/flan-t5-base"` in [qa_engine.py](qa_engine.py); the rest of
the pipeline is unchanged.

**First question is slow.** Model download plus load. Later questions are fast, and
`st.cache_resource` keeps both models in memory.

---

## Limitations

Deliberately kept simple so the RAG mechanics stay readable:

- **No OCR** — text-based PDFs only.
- **Small LLM** — FLAN-T5-small extracts facts well but won't write essays.
- **No conversation memory in retrieval** — each question is embedded on its own, so
  follow-ups like "and what about the second one?" won't resolve the pronoun.
- **Dense retrieval only** — no BM25/hybrid search and no reranker, both of which are
  the usual next upgrades.
- **`indexed_filenames()` scrolls the collection** — fine for thousands of chunks, not
  for millions; a production app would track documents in its own table.
