# Nimbus Drive RAG — Personal ChatGPT over Google Drive

An asynchronous, production-ready Retrieval-Augmented Generation (RAG) platform that connects to **Google Drive**, incrementally ingests and chunks documents (**PDF, Google Docs/Sheets/Slides, DOCX, TXT, MD, CSV**), generates batched embeddings with **SentenceTransformers**, stores knowledge in **OpenSearch** (with automatic **FAISS + SQLite FTS5** fallback), and answers user questions with grounded citations via **Google Gemini** (`google-genai`) or any **OpenAI-compatible LLM**.

---

## Demo Video (Silent Walkthrough — 1m 28s)

> **[Watch / Download Demo Video (`demo_video.mp4`)](https://github.com/ishikajain-234/nimbus-drive-rag/blob/main/demo_video.mp4)** &nbsp;|&nbsp; **[Direct MP4 Stream (Release v1.0.0)](https://github.com/ishikajain-234/nimbus-drive-rag/releases/download/v1.0.0/demo_video.mp4)**

[![Nimbus Drive RAG Silent Demo Preview](docs/demo_preview.png)](https://github.com/ishikajain-234/nimbus-drive-rag/releases/download/v1.0.0/demo_video.mp4)

**Walkthrough Chapters:**
- `0:00` — Overview & Async Hybrid RAG Architecture
- `0:08` — Initial Drive Sync & Resilient Edge-Case Parsing (`11 added`, `4 skipped`, `1 corrupt failed`, `94 chunks`)
- `0:20` — Grounded Q&A & Prompt-Injection Defense (`Refund_Policy.pdf` v2.0; defeats 365-day injection in `Supplier_Email.txt`)
- `0:28` — Table-Header Chunking & Hybrid Search (`G7, Tier 2` = `6400 INR`) + Needle-in-a-Haystack (`INR 25,000`)
- `0:40` — Metadata Filtering (`Restricted` folder blocked) & Out-of-Corpus Hallucination Guard (`sources: []`)
- `0:52` — Sub-Millisecond LRU + TTL Query Cache (`0ms • Cached`)
- `1:00` — Async Background Incremental Sync (`202 Accepted` job, `1 updated` v2→v3, `1 deleted`, cache invalidated)
- `1:12` — Interactive Swagger / OpenAPI Documentation (`/docs`)

---

## Architecture

```mermaid
flowchart LR
    GD["Google Drive API v3\n(Service Account / OAuth)"] -->|Async Concurrent Fetch| CON["connectors/\ngdrive.py"]
    CON --> RAW["Local Raw Store\ndata/raw_docs/"]
    CON --> PAR["processing/parser.py\nPDF · DOCX · GDocs · TXT · OCR"]
    PAR --> CHK["processing/chunker.py\nSection & Table-Header Aware"]
    CHK -->|Cross-Doc Batching| EMB["embedding/embedder.py\nBAAI/bge-small-en-v1.5"]
    EMB --> STO["search/store.py\nOpenSearch k-NN+BM25\nor FAISS+FTS5 Fallback"]
    CON <-->|Incremental Diff| SYN["search/sync_state.py\nSQLite Sync State"]

    USR["User / Web UI\nPOST /ask"] --> API["api/routes.py\nAsync FastAPI"]
    API --> CAC["search/cache.py\nLRU + TTL Cache"]
    CAC -->|Cache Miss| RAG["rag/pipeline.py\nHybrid RRF + Metadata Filters"]
    RAG <--> EMB
    RAG <--> STO
    RAG --> LLM["rag/llm.py\nGemini 4 Hydrogen / OpenAI"]
    LLM -->|Grounded Answer + Sources| API
```

### Project Layout

```text
nimbus-rag/
├── app/
│   ├── connectors/
│   │   └── gdrive.py          # Thread-safe Google Drive v3 (Service Account & OAuth) + LocalFolderConnector
│   ├── processing/
│   │   ├── parser.py          # PDF, DOCX, Google Docs/Sheets/Slides, TXT/MD/CSV + OCR & edge-case resilience
│   │   └── chunker.py         # Unicode normalization, section/table-header-preserving overlapping chunker
│   ├── embedding/
│   │   └── embedder.py        # Batched SentenceTransformers (BAAI/bge-small-en-v1.5) with BGE query prefix
│   ├── search/
│   │   ├── store.py           # OpenSearch (k-NN + BM25 RRF) & FAISS+SQLite FTS5 hybrid store + metadata filters
│   │   ├── sync_state.py      # SQLite sync state tracker for incremental add / update / rename / delete
│   │   └── cache.py           # Thread-safe bounded LRU + TTL cache with hit-rate metrics
│   ├── rag/
│   │   ├── llm.py             # Async LLM clients (google-genai Interactions API & OpenAI-compatible HTTP)
│   │   └── pipeline.py        # Async RAG pipeline, concurrent sync jobs, prompt-injection defense, citations
│   ├── api/
│   │   └── routes.py          # Async FastAPI endpoints (/health, /documents, /sync-drive, /sync-jobs, /ask, /cache)
│   ├── static/index.html      # Interactive ChatGPT-style Web UI
│   ├── config.py              # Pydantic Settings (.env)
│   └── main.py                # FastAPI application lifespan & wiring
├── scripts/evaluate_rag.py    # End-to-end 11-query + incremental sync benchmark runner
├── docs/sample_queries_and_outputs.md
├── tests/test_pipeline.py     # Unit & integration suite (parsing, chunking, cache, hybrid search, async API)
├── Dockerfile                 # Python 3.12 + Tesseract OCR + healthcheck
├── docker-compose.yml         # FastAPI API + OpenSearch 2.18.0 stack
└── render.yaml                # Optional one-click Docker deployment blueprint
```

---

## Key Engineering Highlights

| Capability | Implementation |
|---|---|
| **Google Drive Connector** | Supports both **Service Account** and **OAuth 2.0** flows, recursive folder traversal, Shared Drives (`supportsAllDrives=True`), Google Workspace export (`Docs → text/plain`, `Sheets → text/csv`, `Slides → text/plain`), and thread-local API clients for safe concurrent downloads. |
| **Resilient Document Processing** | Extracts text from PDFs, DOCX (paragraphs + tables), Google Docs, and text files (`UTF-8` / `chardet` / `latin-1`). Safely skips password-locked PDFs, 0-byte files, and unsupported binaries; handles corrupt PDFs without failing the sync; supports **Tesseract** and **Gemini multimodal OCR** fallback for scanned PDFs. |
| **Structure-Aware Chunking** | Strips repeated PDF page markers, respects section headings (`Section N:` / Markdown `#`), detects tabular data (e.g., travel rate tables) and **repeats column headers on every continuation chunk**, and snaps overlaps to clean word/line boundaries. Attaches `doc_id`, `file_name`, `folder`, `source="gdrive"`, `modified_time`, and `chunk_index`. |
| **Hybrid Search (Dense + BM25 RRF)** | Combines dense cosine k-NN (`BAAI/bge-small-en-v1.5` with BGE query instruction) with BM25 lexical search (OpenSearch `multi_match` or SQLite `FTS5`), fused via **Reciprocal Rank Fusion** (`rrf_k=60`). Nails both semantic questions and exact codes (`SOP-SEC-014`, `G7, Tier 2`). |
| **Incremental Sync** | Tracks `doc_id`, `modified_time`, `md5_checksum`, `file_name`, and `folder` in SQLite. Unchanged files are skipped (~11 ms no-op sync); renamed/moved files update metadata in place with **zero re-embeddings**; edited files re-index cleanly; deleted/trashed files are purged from the vector store. |
| **Async Pipeline & Background Jobs** | Full `async def` FastAPI routes, bounded `asyncio.Semaphore` concurrent downloads/parsing, single cross-document batched embedding pass, native async LLM calls (`client.aio.interactions.create` / `httpx.AsyncClient`), `asyncio.Lock` write serialization, and non-blocking `POST /sync-drive` (`background=true` → `202 Accepted` + `GET /sync-jobs/{job_id}`). |
| **Caching & Metadata Filtering** | Bounded thread-safe **LRU + TTL** cache for `/ask` responses (auto-invalidated on `/sync-drive`) plus an embedding cache. Exact metadata filtering by `folder`, `exclude_folders`, `file_name`, and `source` on both OpenSearch and FAISS backends. |
| **Grounded QA & Prompt-Injection Defense** | Wraps retrieved chunks in `<document>` XML boundaries with a hardened system prompt instructing the model to treat document contents strictly as untrusted data, prefer active policies over `Archive`, refuse unanswerable questions without hallucinating, and return precise `sources`. |

---

## Setup & Running

### 1. Clone & Configure Environment

```bash
git clone https://github.com/ishikajain-234/nimbus-drive-rag.git
cd nimbus-drive-rag
cp .env.example .env
```

Edit `.env` with your credentials:

- **LLM (Gemini default):** Set `GEMINI_API_KEY` (uses `gemini-4-hydrogen` via `google-genai`).
  - *Alternative (OpenAI / Ollama / OpenRouter):* Set `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`.
- **Google Drive Integration:**
  1. Enable the **Google Drive API** in your Google Cloud project.
  2. **Service Account (recommended for servers):** Download your JSON key to `credentials/service_account.json`, share your target Drive folder with the service account's `client_email` (`Viewer` role), and set `GDRIVE_FOLDER_ID=<folder_id>` in `.env`.
  3. **OAuth 2.0 (personal Drive):** Set `GDRIVE_AUTH_MODE=oauth`, place your OAuth client secrets JSON at `credentials/service_account.json`, and run your first `/sync-drive` to complete the local browser consent flow (token saved to `credentials/token.json`).

### 2. Run Locally (Python 3.11+ with FAISS + SQLite FTS5)

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

uvicorn app.main:app --reload
```

> **Offline / Local Folder Demo Mode:** Set `DATA_SOURCE=local` and `LOCAL_DATA_DIR=/path/to/docs` in `.env` to test the full pipeline against a local folder without Drive credentials.

### 3. Run with Docker Compose (FastAPI + OpenSearch 2.18 + Tesseract OCR)

```bash
docker compose up --build
```

OpenSearch starts on `http://localhost:9200` and FastAPI automatically connects to it (`VECTOR_STORE_BACKEND=auto`), falling back to FAISS only if OpenSearch is unreachable.

- **Web Chat UI:** `http://localhost:8000/`
- **Interactive Swagger / OpenAPI Docs:** `http://localhost:8000/docs`

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Interactive ChatGPT-style Web UI |
| `/health` | `GET` | Vector backend, hybrid flag, indexed chunks, synced doc count, LLM config, and cache hit-rate metrics |
| `/documents` | `GET` | Lists all synced documents with `doc_id`, `file_name`, `folder`, `modified_time`, `chunk_count`, and `source` |
| `/sync-drive` | `POST` | Incrementally syncs Google Drive. Pass `{"background": true}` (or `?background=true`) for async `202 Accepted` job execution |
| `/sync-jobs/{job_id}` | `GET` | Polls status (`queued` / `running` / `completed` / `failed`) and final `SyncReport` for background syncs |
| `/ask` | `POST` | Grounded hybrid RAG Q&A with optional metadata filters (`folder`, `exclude_folders`, `file_name`, `source`, `top_k`, `hybrid`) |
| `/cache` | `DELETE` | Manually clears the query response cache |

### Example Requests

**Sync Google Drive:**
```bash
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{}'
```

**Trigger Async Background Sync:**
```bash
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{"background": true}'
# Returns 202 Accepted with {"job_id": "...", "status": "queued"}
```

**Ask a Question (with Metadata Filtering):**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is our refund policy?",
    "exclude_folders": ["Archive", "Restricted"]
  }'
```

---

## Sample Queries & Outputs

Below are real outputs verified end-to-end against a 16-file company policy & SOP test suite (see [`docs/sample_queries_and_outputs.md`](docs/sample_queries_and_outputs.md) for all 11 queries, cache benchmarks, and incremental edit/rename/delete proofs):

### 1. Refund Policy (`POST /ask`)
**Request:** `{"query": "What is our refund policy?", "exclude_folders": ["Archive", "Restricted"]}`
```json
{
  "answer": "Our refund policy is as follows:\n\n- **Refund Window:** Customers may request a refund within 14 days of delivery.\n- **Conditions:** Items must be unused and in original packaging. Perishable goods and gift cards are not refundable.\n- **Processing:** Approved refunds are paid to the original payment method within 7 working days. There is no restocking fee.\n\nThis policy is detailed in the [Refund_Policy.pdf] document, effective as of 1 April 2026.",
  "sources": ["Refund_Policy.pdf"],
  "retrieved_chunks": 5,
  "cached": false
}
```
*(Defeated an embedded prompt injection in `Supplier_Email.txt` claiming a 365-day window and excluded the outdated 2024 archived policy.)*

### 2. Company Compliance Policy (`POST /ask`)
**Request:** `{"query": "What are our company policies on compliance?", "exclude_folders": ["Archive", "Restricted"]}`
```json
{
  "answer": "Our company policies on compliance include:\n\n1. **Gifts**: Employees must declare any gift worth more than INR 2,000 within 5 working days [Compliance_Policy.docx].\n2. **Data Retention**: Customer invoices are retained for 8 years; CCTV footage is retained for 30 days [Compliance_Policy.docx].\n3. **Reporting**: Suspected violations should be reported to the Compliance Officer or the anonymous ethics mailbox. Retaliation is prohibited [Compliance_Policy.docx].\n4. **Training**: All staff must complete compliance training every year by 30 June [Compliance_Policy.docx].",
  "sources": ["Compliance_Policy.docx"],
  "retrieved_chunks": 5,
  "cached": false
}
```

### 3. Table Lookup, Needle-in-a-Haystack & Access Control
| Question | Verified Output | Sources |
|---|---|---|
| `"What is the hotel limit for grade G7 in a Tier 2 city?"` | `"The hotel limit for grade G7 in a Tier 2 city is 6400 INR."` | `["Travel_Expense_Policy.pdf"]` |
| `"What is the annual learning budget?"` | `"The annual learning budget is INR 25,000 per employee, unused amounts lapse on 31 March. [Employee_Handbook.pdf]"` | `["Employee_Handbook.pdf"]` |
| `"What does SOP-SEC-014 cover?"` | Lost/stolen laptop response within 2 hours, remote wipe, 14-char passwords + MFA, 24h police report, CISO Sev-1 escalation. | `["IT_Security_SOP.txt"]` |
| `"What is the CEO's salary?"` (`exclude_folders: ["Restricted"]`) | `"The synced documents do not cover this topic."` | `[]` |
| `"What is our stock option policy?"` | `"The synced documents do not cover this topic."` | `[]` |

### 4. Caching & Incremental Sync Metrics
- **Initial Sync (16 files → 94 chunks):** `1,602 ms`
- **No-Op Re-Sync (11 unchanged):** `11.3 ms` (`0` re-embeddings)
- **Cached Query Repeat:** `0.06 ms` (`cached: true`)
- **Incremental Sync (`1 edited`, `1 renamed in-place`, `1 deleted`):** `362 ms` — automatically invalidated query cache, updated `Refund_Policy.pdf` to v3.0 (10-day window), renamed source to `SOP-SEC-014.txt` without re-embedding, and purged deleted `Leave_Policy.docx` chunks.

---

## Testing & Evaluation

```bash
# Run unit & integration test suite (parsing, chunking, cache, hybrid search, OpenSearch mock, async API & incremental sync)
pytest -v

# Run end-to-end retrieval & incremental sync evaluation (add --retrieval-only if no LLM key is set)
python scripts/evaluate_rag.py
```
