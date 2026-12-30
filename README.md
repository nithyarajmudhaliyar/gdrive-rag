# Google Drive RAG Engine

A production-clean **Personal ChatGPT over Google Drive** backend built with FastAPI, Google Drive API v3, structure-aware document processing, `BAAI/bge-small-en-v1.5` embeddings, hybrid BM25 + k-NN retrieval (OpenSearch or local FAISS), strict closed-book grounding, incremental SQLite sync, and sync-versioned TTL/LRU caching.

## Features

- **Core:** Google Drive sync (`POST /sync-drive`, async `wait=false` or blocking `wait=true`), PDF / Google Docs / DOCX / TXT parsing, local raw mirror (`storage/raw_docs/`), embeddings, vector storage, grounded Q&A (`POST /ask`).
- **Strong:** Structure-aware recursive chunking (~800 chars, ~120-char word-aligned overlap) with full provenance metadata, BM25 + dense cosine hybrid retrieval (RRF), strict grounding + similarity refusal gate (`SIMILARITY_THRESHOLD=0.42`), deterministic citation post-validation.
- **Bonus 1 — Incremental Sync:** SQLite `storage/sync_state.db` tracks `doc_id`, `modified_time`, and `md5_checksum` to add new, re-index modified, skip unchanged, and prune deleted Drive files.
- **Bonus 2 — Versioned Caching:** LRU query embedding cache + sync-versioned TTL/LRU answer cache automatically invalidated whenever `sync_version` increments after a Drive change.
- **Bonus 3 — Metadata Filtering:** Exact-match `filters` (`file_name`, `doc_id`, `mime_type`, `source` — single string or list of strings) enforced in both OpenSearch (`term`/`terms` pre-filtering) and FAISS.
- **Bonus 4 — Async Pipeline:** Non-blocking background sync jobs (`202 Accepted` + `GET /sync-status/{job_id}`), serialized via `asyncio.Lock`, bounded concurrency via `asyncio.Semaphore`, CPU work offloaded with `asyncio.to_thread`, and bulk indexing.

## Architecture

```mermaid
flowchart TB
    subgraph SYNC["POST /sync-drive (Async Incremental Pipeline)"]
        S1["POST /sync-drive\n(wait=false -> 202 | wait=true -> 200)"] --> S2["asyncio.Lock + Credential/Folder Check"]
        S2 --> S3["Google Drive API v3\nlist_files (non-trashed)"]
        S3 --> S4["Diff vs SQLite sync_state.db\n(add / update / skip / delete)"]
        S4 --> S5["Bounded Workers\n(asyncio.Semaphore + to_thread)"]
        S5 --> S6["Download/Export + Mirror\nstorage/raw_docs/"]
        S6 --> S7["Parsers (PDF/DOCX/Docs/TXT)\nCleaner + Recursive Chunker"]
        S7 --> S8["BGE-small-en-v1.5\nBatched L2 Embeddings"]
        S8 --> S9["Bulk Upsert & Delete Prune\nOpenSearch | FAISS"]
        S9 --> S10["Update SQLite State +\nIncrement sync_version"]
    end

    subgraph ASK["POST /ask (Cached Hybrid RAG Pipeline)"]
        Q1["POST /ask\n{query, top_k, filters}"] --> Q2["Versioned TTL/LRU Answer Cache\n(query, top_k, filters, sync_version)"]
        Q2 -->|cache hit| Q9["Return JSON\n(cached: true)"]
        Q2 -->|cache miss| Q3["Query Embedder\n(LRU Embedding Cache)"]
        Q3 --> Q4["Hybrid Search + Metadata Filters\nBM25 + k-NN -> RRF"]
        Q4 --> Q5{"Refusal Gate\nmax cosine >= SIMILARITY_THRESHOLD?"}
        Q5 -->|no| Q6["Grounded Refusal\n(sources: [], citations: [], no LLM call)"]
        Q5 -->|yes| Q7["BaseLLM (Gemini / OpenAI / Stub)\nStrict Closed-Book JSON"]
        Q7 --> Q8["Post-Validate Citations\nDeduplicate & Order Sources"]
        Q8 --> Q10["Store in Versioned Cache\nReturn Answer (cached: false)"]
    end

    S10 -.->|sync_version bump invalidates cache| Q2
```

## Google Cloud Console Setup

### Option A: Service Account (Default — Best for APIs & Docker)

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create or select a project.
2. Go to **APIs & Services → Library**, search for **Google Drive API**, and click **Enable**.
3. Go to **IAM & Admin → Service Accounts** and click **Create Service Account** (e.g. `gdrive-rag-reader`).
4. Open the created service account → **Keys → Add Key → Create new key → JSON** and download the file.
5. Save the key to `credentials/service_account.json` (git-ignored) and set `GDRIVE_AUTH_MODE=service_account` and `GDRIVE_SERVICE_ACCOUNT_FILE=credentials/service_account.json` in `.env`.
6. Open your target Google Drive folder in the browser, click **Share**, add the service account email (`...@...iam.gserviceaccount.com`) as **Viewer**, and copy the folder ID from the URL (`https://drive.google.com/drive/folders/<FOLDER_ID>`) into `GDRIVE_FOLDER_ID`.
7. Upload the files in `sample_docs/` to that folder if you want ready-to-query sample policies.

### Option B: OAuth 2.0 (Personal Google Account)

1. In Google Cloud Console, enable **Google Drive API**.
2. Configure **APIs & Services → OAuth consent screen** (External/Internal, add scope `https://www.googleapis.com/auth/drive.readonly`, and add your Google account as a test user).
3. Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID → Desktop app**.
4. Download the JSON file to `credentials/oauth_client_secret.json`.
5. Set `GDRIVE_AUTH_MODE=oauth`, `GDRIVE_OAUTH_CLIENT_SECRETS_FILE=credentials/oauth_client_secret.json`, and `GDRIVE_OAUTH_TOKEN_FILE=credentials/oauth_token.json` in `.env`.
6. Trigger the first sync locally from an interactive terminal; the browser consent flow will save `credentials/oauth_token.json` (mode `0600`) for automatic headless token refreshes afterwards.

## Running Locally (FAISS + BM25 Fallback)

```bash
cp .env.example .env
# Edit .env with GDRIVE_FOLDER_ID, GEMINI_API_KEY (or OPENAI_API_KEY), and credentials path.

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

## Running with Docker Compose (OpenSearch Hybrid Mode)

```bash
cp .env.example .env
# Place credentials in ./credentials/ and set GDRIVE_FOLDER_ID + LLM API key in .env.

docker compose up --build
```

This runs:

- `opensearch` (single-node OpenSearch 2.18.0, security disabled for local dev, persisted `opensearch-data` volume) on port `9200`.
- `api` (FastAPI with `VECTOR_STORE=opensearch`, `OPENSEARCH_HOST=opensearch`, `OPENSEARCH_URL=` cleared) on port `8000`, mounting `./storage`, `./credentials` (read-write for OAuth token refresh persistence), and a named `hf-cache` volume for Hugging Face model weights.

## Web UI (`/ui`)

Open **[http://localhost:8000/ui](http://localhost:8000/ui)** (visiting `GET /` automatically redirects to `/ui`) to interactively test every endpoint from a zero-build vanilla HTML/CSS/ES6 JS frontend (`app/static/`):

- **Sync & Index Inspector (left sidebar):** live `GET /health` status strip (`status`, `vector_store`, `documents_indexed`, `sync_version`), Drive sync controls (`folder_id` override, `Force full sync`, async polling vs blocking `wait=true`), Last Sync Report card with collapsible per-file errors, and synced document list with MIME badges.
- **Metadata Filter Controls:** per-document checkboxes (`filters.file_name`), MIME type dropdown (`filters.mime_type`), `top_k` slider (`1–10`), and `Clear filters`.
- **Chat & Citation Inspector (main area):** `localStorage`-persisted chat thread, collapsible quick-test prompt chips, **`Live`** vs **`Cached`** badges with client-side latency (`ms`), **`Out of Scope / Refusal`** badge, `sources[]` chips, collapsible `Citations (N)` cards with similarity bars and excerpts, and a one-click **`Re-run last query`** button.

## Environment Configuration (`.env`)

| Variable                           | Default                                                     | Description                                                |
| ---------------------------------- | ----------------------------------------------------------- | ---------------------------------------------------------- |
| `APP_NAME`                         | `Google Drive RAG Engine`                                   | FastAPI title                                              |
| `APP_ENV`                          | `development`                                               | Runtime environment label                                  |
| `LOG_LEVEL`                        | `INFO`                                                      | Python logging level                                       |
| `CORS_ORIGINS`                     | `["*"]`                                                     | Allowed CORS origins (JSON list or comma-separated)        |
| `WARMUP_ON_STARTUP`                | `true`                                                      | Ensure vector store index on startup                       |
| `PRELOAD_EMBEDDER_ON_STARTUP`      | `false`                                                     | Eagerly load Hugging Face model during lifespan startup    |
| `STORAGE_DIR`                      | `storage`                                                   | Base directory for local artifacts                         |
| `RAW_DOCS_DIR`                     | `storage/raw_docs`                                          | Local raw-file mirror (`{doc_id}_{sanitized_name}`)        |
| `STATE_DB_PATH`                    | `storage/sync_state.db`                                     | SQLite incremental sync state & job history DB             |
| `FAISS_DIR`                        | `storage/faiss`                                             | Persisted `index.faiss` and `metadata.json` directory      |
| `GDRIVE_AUTH_MODE`                 | `service_account`                                           | `service_account` or `oauth`                               |
| `GDRIVE_FOLDER_ID`                 | `""`                                                        | Root Google Drive folder ID to sync                        |
| `GDRIVE_SERVICE_ACCOUNT_FILE`      | `credentials/service_account.json`                          | Path to Service Account JSON key                           |
| `GDRIVE_OAUTH_CLIENT_SECRETS_FILE` | `credentials/oauth_client_secret.json`                      | Path to OAuth Desktop client JSON                          |
| `GDRIVE_OAUTH_TOKEN_FILE`          | `credentials/oauth_token.json`                              | Path where OAuth token JSON is persisted                   |
| `GDRIVE_INCLUDE_SUBFOLDERS`        | `true`                                                      | Recursively traverse subfolders inside `GDRIVE_FOLDER_ID`  |
| `GDRIVE_PAGE_SIZE`                 | `100`                                                       | Drive API `pageSize` per listing request                   |
| `CHUNK_SIZE`                       | `800`                                                       | Target chunk size in characters                            |
| `CHUNK_OVERLAP`                    | `120`                                                       | Word-aligned overlap between adjacent chunks               |
| `MAX_FILE_SIZE_MB`                 | `50`                                                        | Maximum downloadable file size                             |
| `HEADER_FOOTER_MIN_PAGES`          | `3`                                                         | Minimum pages before running header/footer stripping       |
| `HEADER_FOOTER_REPEAT_RATIO`       | `0.6`                                                       | Fraction of pages an edge line must repeat on to strip     |
| `EMBEDDING_MODEL`                  | `BAAI/bge-small-en-v1.5`                                    | SentenceTransformer model ID                               |
| `EMBEDDING_DIM`                    | `384`                                                       | Vector dimensionality                                      |
| `EMBEDDING_BATCH_SIZE`             | `32`                                                        | Batch size for document embedding                          |
| `EMBEDDING_QUERY_INSTRUCTION`      | `Represent this sentence for searching relevant passages: ` | BGE retrieval query prefix                                 |
| `QUERY_EMBEDDING_CACHE_SIZE`       | `512`                                                       | Max cached query embeddings (LRU)                          |
| `VECTOR_STORE`                     | `faiss`                                                     | `faiss` (local fallback) or `opensearch` (Docker default)  |
| `OPENSEARCH_URL`                   | `None`                                                      | Optional full URL override (e.g. `http://opensearch:9200`) |
| `OPENSEARCH_HOST`                  | `localhost`                                                 | OpenSearch hostname                                        |
| `OPENSEARCH_PORT`                  | `9200`                                                      | OpenSearch port                                            |
| `OPENSEARCH_USE_SSL`               | `false`                                                     | Enable TLS for OpenSearch                                  |
| `OPENSEARCH_VERIFY_CERTS`          | `false`                                                     | Verify OpenSearch TLS certificates                         |
| `OPENSEARCH_USERNAME`              | `""`                                                        | Optional OpenSearch basic auth username                    |
| `OPENSEARCH_PASSWORD`              | `""`                                                        | Optional OpenSearch basic auth password                    |
| `OPENSEARCH_INDEX_NAME`            | `gdrive_rag_chunks`                                         | OpenSearch index name                                      |
| `OPENSEARCH_TIMEOUT`               | `30`                                                        | OpenSearch client request timeout (seconds)                |
| `RETRIEVAL_TOP_K`                  | `5`                                                         | Default top-k chunks returned by hybrid search             |
| `RETRIEVAL_CANDIDATE_K`            | `24`                                                        | Per-branch candidate depth before RRF fusion               |
| `RRF_K`                            | `60`                                                        | Reciprocal Rank Fusion smoothing constant                  |
| `SIMILARITY_THRESHOLD`             | `0.42`                                                      | Refusal gate minimum best dense cosine similarity          |
| `MAX_CONTEXT_CHARS`                | `12000`                                                     | Prompt context character budget                            |
| `ANSWER_CACHE_MAX_SIZE`            | `256`                                                       | Max cached answers (LRU)                                   |
| `ANSWER_CACHE_TTL_SECONDS`         | `3600`                                                      | Answer cache TTL in seconds                                |
| `SYNC_MAX_CONCURRENCY`             | `4`                                                         | Max concurrent file downloads/parses (`asyncio.Semaphore`) |
| `SYNC_BULK_BATCH_SIZE`             | `100`                                                       | Chunks per bulk vector store upsert batch                  |
| `LLM_PROVIDER`                     | `gemini`                                                    | `gemini`, `openai`, or `stub`                              |
| `GEMINI_API_KEY`                   | `""`                                                        | Google Gemini API key                                      |
| `GEMINI_MODEL`                     | `gemini-2.5-flash`                                          | Gemini model ID                                            |
| `OPENAI_API_KEY`                   | `""`                                                        | Optional OpenAI API key                                    |
| `OPENAI_MODEL`                     | `gpt-4o-mini`                                               | OpenAI model ID                                            |
| `LLM_TEMPERATURE`                  | `0.0`                                                       | Sampling temperature                                       |
| `LLM_MAX_RETRIES`                  | `3`                                                         | Retry count on HTTP 429/503                                |
| `LLM_RETRY_BASE_DELAY`             | `1.0`                                                       | Exponential backoff base delay (seconds)                   |
| `LLM_TIMEOUT_SECONDS`              | `30`                                                        | LLM request timeout (seconds)                              |

## API Examples

### 1. Health Check (`GET /health`)

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "vector_store": "faiss",
  "documents_indexed": 3,
  "sync_version": 1
}
```

### 2. Async Sync (`POST /sync-drive`, `wait=false`)

```bash
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{}'
```

HTTP `202 Accepted`:

```json
{
  "job_id": "8a4f2c1b9e034d2aa9e5b731d7b112c0",
  "status": "queued",
  "message": "Sync job started"
}
```

### 3. Blocking Sync (`POST /sync-drive`, `wait=true`)

```bash
curl -X POST http://localhost:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{"folder_id": null, "force_full_sync": false, "wait": true}'
```

HTTP `200 OK`:

```json
{
  "job_id": "9f10b7d1a2c34e5fb8c1d2e3f4a5b6c7",
  "status": "completed",
  "added": 3,
  "updated": 0,
  "skipped": 0,
  "deleted": 0,
  "chunks_indexed": 14,
  "sync_version": 1,
  "errors": [],
  "duration_ms": 482.15
}
```

### 4. Poll Sync Status (`GET /sync-status/{job_id}`)

```bash
curl http://localhost:8000/sync-status/8a4f2c1b9e034d2aa9e5b731d7b112c0
```

```json
{
  "job_id": "8a4f2c1b9e034d2aa9e5b731d7b112c0",
  "status": "completed",
  "added": 0,
  "updated": 1,
  "skipped": 2,
  "deleted": 0,
  "chunks_indexed": 5,
  "sync_version": 2,
  "errors": [],
  "duration_ms": 214.6,
  "folder_id": "1AbCdEfGhIjKlMnOp",
  "force_full_sync": false,
  "total_files": 3,
  "failed": 0,
  "created_at": "2026-12-29T08:40:00Z",
  "started_at": "2026-12-29T08:40:00Z",
  "finished_at": "2026-12-29T08:40:01Z"
}
```

### 4.5. List Synced Documents (`GET /documents`)

```bash
curl http://localhost:8000/documents
```

```json
{
  "sync_version": 2,
  "total": 3,
  "documents": [
    {
      "doc_id": "1xRefundPolicyDocId",
      "file_name": "refund_policy.txt",
      "mime_type": "text/plain",
      "modified_time": "2026-02-01T00:00:00Z",
      "chunk_count": 5,
      "synced_at": "2026-12-29T08:40:01Z",
      "source": "gdrive",
      "md5_checksum": "d41d8cd98f00b204e9800998ecf8427e",
      "web_view_link": "https://drive.google.com/file/d/1xRefundPolicyDocId/view"
    }
  ]
}
```

### 5. Grounded Q&A — Normal (`POST /ask`)

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How long do credit card refunds take after approval?"}'
```

```json
{
  "answer": "Once approved, Billing Operations initiates refunds within 2 business days, and credit or debit card refunds appear on the statement in 5 to 7 business days.",
  "sources": ["refund_policy.txt"],
  "citations": [
    {
      "doc_id": "1xRefundPolicyDocId",
      "file_name": "refund_policy.txt",
      "chunk_index": 3,
      "page": 1,
      "score": 0.8124,
      "excerpt": "Once a refund request is approved, Billing Operations initiates the refund within 2 business days..."
    }
  ],
  "cached": false
}
```

### 6. Grounded Q&A — Metadata-Filtered (`POST /ask`)

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is our refund policy?",
    "top_k": 5,
    "filters": {
      "file_name": ["refund_policy.txt"],
      "doc_id": null,
      "mime_type": null,
      "source": "gdrive"
    }
  }'
```

```json
{
  "answer": "Customers may request a full refund within 30 calendar days of initial purchase; annual plans canceled between days 31 and 90 qualify for a prorated refund minus a 10% administrative fee.",
  "sources": ["refund_policy.txt"],
  "citations": [
    {
      "doc_id": "1xRefundPolicyDocId",
      "file_name": "refund_policy.txt",
      "chunk_index": 0,
      "page": 1,
      "score": 0.8421,
      "excerpt": "Customers who subscribe directly to Acme Cloud Services monthly or annual self-serve plans may request a full refund within 30 calendar days..."
    }
  ],
  "cached": false
}
```

### 7. Grounded Q&A — Cache Hit (`POST /ask`)

Repeating the exact same request (or differing only in case/whitespace) before the next Drive mutation returns instantly without invoking the embedder or LLM:

```json
{
  "answer": "Once approved, Billing Operations initiates refunds within 2 business days, and credit or debit card refunds appear on the statement in 5 to 7 business days.",
  "sources": ["refund_policy.txt"],
  "citations": [
    {
      "doc_id": "1xRefundPolicyDocId",
      "file_name": "refund_policy.txt",
      "chunk_index": 3,
      "page": 1,
      "score": 0.8124,
      "excerpt": "Once a refund request is approved, Billing Operations initiates the refund within 2 business days..."
    }
  ],
  "cached": true
}
```

### 8. Grounded Q&A — Out-of-Scope Refusal (`POST /ask`)

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the recipe for chocolate souffle on Mars?"}'
```

```json
{
  "answer": "I couldn't find relevant information in the synced Google Drive documents.",
  "sources": [],
  "citations": [],
  "cached": false
}
```

## Design Trade-offs & Production Scaling Notes

- **Hybrid RRF vs. Dense-Only Search:** Dense embeddings (`BAAI/bge-small-en-v1.5`) capture paraphrases and semantic intent, while BM25 excels on exact policy IDs (`SOP-SEC-014`), dollar figures (`$5,000`), acronyms (`DSAR`, `ARN`), and proper nouns. Fusing both branches with Reciprocal Rank Fusion (RRF) avoids fragile score calibration between unbounded BM25 scores and bounded cosine similarities, and OpenSearch executes both branches with native `term`/`terms` pre-filtering so selective filters never starve recall.
- **Incremental Sync Diffing:** Tracking `(doc_id, modified_time, md5_checksum)` in SQLite lets routine syncs skip unchanged files without downloading bytes or calling the embedder, while still catching Google Docs (which omit `md5Checksum` in Drive v3) via `modified_time` and catching content-only binary swaps via `md5_checksum`. Pruning deleted `doc_id`s removes both vector chunks and raw mirror files. At larger scale, replace polling with Drive `changes().watch` push webhooks and a durable worker queue (Celery/Temporal/SQS) so multiple API replicas share ingestion state.
- **Cache Invalidation via `sync_version`:** Keying the TTL/LRU answer cache by `(normalized_query, top_k, filters, sync_version)` gives `O(1)` global invalidation on any Drive add/update/delete without complex document-to-query dependency graphs, while preserving warm cache entries during no-op syncs. In multi-replica deployments, swap the in-process `OrderedDict` cache for Redis storing `sync_version` in Postgres/Redis so all pods share cache hits and invalidate atomically.
- **Local FAISS vs. OpenSearch:** `FaissVectorStore` (`IndexFlatIP` + `BM25Okapi`) gives zero-infrastructure local development with exact cosine similarity and disk persistence, though deletions rebuild the flat index in memory. Production workloads above ~100k chunks should run `OpenSearchVectorStore` with multi-node replication, TLS/auth enabled, and Lucene HNSW tuning (`m`, `ef_construction`).

### Known Limitations & Production Notes

- **Scanned / Image-Only PDFs:** Text extraction uses PyMuPDF's embedded text layer; scanned PDFs require an OCR pre-processing stage (e.g., Tesseract or Google Document AI) before chunking.
- **Superseded / Conflicting Policies (`Archive/`):** All non-trashed supported files under `GDRIVE_FOLDER_ID` are indexed equally. If a Drive tree contains older policy drafts under `Archive/` folders, exclude them during sync or pass metadata `filters` so answers stay anchored to current policies.
- **Document-Level ACLs (`Restricted/`):** Service-account sync indexes everything shared with the service account into one shared vector index; multi-user deployments serving `Restricted/` folders should propagate Drive ACLs/permissions into chunk metadata and enforce caller-scoped pre-filters on every `/ask` request.
- **Linux Docker Bind Mounts:** Before running `docker compose up` on Linux, run `mkdir -p storage credentials` owned by UID `1000` (matching the container's `appuser`) so Docker does not auto-create `./storage` as `root:root`.

## Testing

```bash
.venv/bin/pytest tests/ -v
```

All tests run fully offline using mocked Drive APIs, mocked OpenSearch queries, real PDF/DOCX/TXT fixtures, persistent FAISS + BM25 search, and `StubLLMProvider`.

## Demo Video Link

[Link](https://drive.google.com/file/d/1Pwx-p6nKVlmXacSaWCyncADgD9b-qG_i/view?usp=sharing)
