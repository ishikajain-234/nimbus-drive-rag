# Nimbus Drive RAG — ChatGPT over Google Drive

A production-ready Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Google Drive API**, **SentenceTransformers**, **OpenSearch** (with automatic **FAISS** fallback), and **Google Gemini** (`google-genai`).

## Architecture

```text
app/
├── connectors/gdrive.py     # Google Drive (Service Account / OAuth) + LocalFolderConnector
├── processing/
│   ├── parser.py            # PDF, DOCX, Google Docs, TXT (+ corrupt/locked/scanned/latin1 edge cases)
│   └── chunker.py           # Text normalization + overlapping recursive chunking with metadata
├── embedding/embedder.py    # Batched SentenceTransformers embeddings (BAAI/bge-small-en-v1.5)
├── search/
│   ├── store.py             # OpenSearch k-NN + FAISS/SQLite fallback with metadata filtering
│   └── sync_state.py        # SQLite sync state for incremental add / update / rename / delete
├── rag/pipeline.py          # Incremental sync orchestration, query cache, Gemini grounded QA
└── api/routes.py            # GET /health, POST /sync-drive, POST /ask
```

### Key Features
- **Incremental Sync:** Tracks `doc_id`, `modified_time`, `md5_checksum`, and `file_name` in SQLite. Only new or modified files are re-embedded; renamed files update metadata in place; deleted/trashed Drive files are removed from the vector index.
- **Resilient Parsing:** Handles corrupt PDFs, password-protected PDFs, scanned/image-only PDFs, 0-byte files, non-UTF-8 (`latin-1`) text files, and unsupported binary files without crashing `/sync-drive`.
- **Metadata Filtering & Caching:** Filter `/ask` queries by `folder` or `exclude_folders` (e.g. `["Archive", "Restricted"]`). Repeated queries are served from an in-memory cache that automatically invalidates on `/sync-drive`.
- **Grounded Gemini Answers:** Uses `google-genai` (`gemini-4-hydrogen`) with strict system instructions to answer only from retrieved context and return unique source filenames.

---

## Setup

### 1. Configure Environment
```bash
cp .env.example .env
```
Fill in:
- `GEMINI_API_KEY`: Your Google Gemini API key.
- `GDRIVE_FOLDER_ID`: The Google Drive folder ID (e.g. `Nimbus_RAG_Test`).
- Place your Google Service Account JSON key at `credentials/service_account.json` (and share the Drive folder with the service account email), **or** set `GDRIVE_AUTH_MODE=oauth` and place your OAuth client secrets at `credentials/service_account.json`.

### 2. Run Locally (with automatic FAISS fallback or local OpenSearch)
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

uvicorn app.main:app --reload
```

### 3. Run with Docker (FastAPI + OpenSearch)
```bash
docker compose up --build
```

---

## API & Web UI

- **Web Chat UI:** Open `http://localhost:8000/` for an interactive ChatGPT-style interface with Google Drive sync stats, folder filters (`Archive`, `Restricted`), clickable sample questions, and source citations.
- **Interactive Swagger Docs:** `http://localhost:8000/docs`

### Health Check
```bash
curl http://localhost:8000/health
```

### Sync Google Drive (`POST /sync-drive`)
```bash
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{}'
```

### Ask Questions (`POST /ask`)
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is our refund policy?",
    "exclude_folders": ["Archive", "Restricted"]
  }'
```

Sample response:
```json
{
  "answer": "Customers may request a full refund within 14 days of purchase with a valid receipt...",
  "sources": ["Refund_Policy.pdf"],
  "retrieved_chunks": 5,
  "cached": false
}
```

---

## Running Tests
```bash
pytest -v
```
