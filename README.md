# 1. Project Title — FinBase Customer Support Assistant

A grounded, citation-backed Retrieval-Augmented Generation (RAG) assistant for FinBase financial policy documents.

The project combines a FastAPI backend, a React customer-support interface, a persistent ChromaDB vector store, and Groq-hosted LLMs to answer customer questions using only evidence retrieved from the supplied FinBase knowledge base.

---

## 2. Problem Statement

FinBase customers need accurate answers about fixed deposits, UPI payments, credit cards, savings accounts, personal loans, KYC, and security policies. Policy information is spread across six separate PDF documents, and general-purpose LLM answers can be inaccurate, outdated, or can confuse rules belonging to different financial products.

The system must therefore:

- Retrieve relevant evidence from the FinBase documents.
- Generate answers that are grounded in the retrieved context.
- Show verifiable document, page, section, policy, and clause references.
- Abstain clearly when the documents do not provide enough evidence.
- Handle customer follow-up questions without using previous assistant answers as financial evidence.

---

## 3. Project Overview

FinBase Customer Support Assistant has two main workflows:

1. **Document ingestion**: Six FinBase PDFs are extracted with PyMuPDF, cleaned, split into structure-aware chunks, embedded with Sentence Transformers, and stored in ChromaDB.
2. **Question answering**: A customer asks a question through the React interface. FastAPI resolves follow-up questions, retrieves relevant chunks, verifies their relevance with an LLM evidence-assessment stage, generates a grounded answer only from verified evidence, and returns verified source references alongside the answer.

The indexed corpus contains **258 extracted document records** (page text and structured tables), which become **1,072 chunks** (959 text chunks and 113 table chunks). The ChromaDB collection is stored persistently under `backend/vector_store/` locally.

---

## 4. Features

- **Grounded RAG answers** limited to the six supplied FinBase documents.
- **Evidence assessment before generation** with three classifications: `SUPPORTED`, `EXPLICITLY_UNSUPPORTED`, and `INSUFFICIENT_EVIDENCE`.
- **Safe abstention** when retrieval is empty, evidence is insufficient, or the assessment output is unusable.
- **Verified source references** containing document name, page, category, section heading, policy reference, and clause reference when available.
- **Conversation-aware follow-up questions** using previous customer questions to rewrite incomplete references into standalone questions.
- **Category-aware retrieval**, including category filtering from the customer interface.
- **React customer support UI** with topic cards, starter questions, loading indicators, markdown-rendered answers, expandable source cards, error messages, retry, and new-conversation reset.
- **Responsive layout** tested at desktop (`1440×900`) and mobile (`390×844`) viewports.
- **FastAPI API** with request validation, CORS configuration, health check, `/api/chat`, and `/chat` alias.
- **Automated evaluation scripts** for retrieval metrics and answer-quality checks.
- **Pytest test suite** covering ingestion, preprocessing, chunking, embeddings, retrieval, citation mapping, grounded answers, conversation memory, API behavior, and evaluation utilities.

---

## 5. Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite 8, JavaScript, custom responsive CSS, Oxlint |
| Backend API | Python 3.11, FastAPI, Uvicorn, Pydantic, pydantic-settings |
| PDF extraction | PyMuPDF (`pymupdf`) |
| Text processing | Custom whitespace/structure cleaning and LangChain text splitters |
| Embeddings | Sentence Transformers (`sentence-transformers`) |
| Vector database | ChromaDB (`chromadb`) with persistent local storage and cosine HNSW indexing |
| LLM orchestration | LangChain Core, `langchain-groq`, Groq API |
| Testing | Pytest, FastAPI TestClient/httpx |
| Evaluation | Custom retrieval and answer-quality evaluation scripts |

---

## 6. System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Offline Document Ingestion"]
        PDFs["6 FinBase PDFs<br/>backend/data/sample_1.pdf ... sample_6.pdf"]
        Loader["PyMuPDF Document Loader<br/>page text + structured tables"]
        Clean["Preprocessing<br/>whitespace and line-break cleaning"]
        Chunk["Structure-Aware Chunking<br/>700-char chunks, 100-char overlap"]
        EmbedDocs["SentenceTransformer<br/>document embeddings"]
        Chroma["ChromaDB Persistent Collection<br/>cosine HNSW index"]

        PDFs --> Loader --> Clean --> Chunk --> EmbedDocs --> Chroma
    end

    subgraph Online["Online Question Answering"]
        UI["React Customer Support UI"]
        API["FastAPI<br/>POST /api/chat or /chat"]
        Validate["Pydantic Request Validation"]
        Memory["In-Memory Conversation History"]
        Resolve["Follow-Up Question Resolution<br/>LLM structured output"]
        Retrieve["Retriever<br/>query embedding, cosine search,<br/>deduplication, optional category filter"]
        Assess["Evidence Assessment<br/>SUPPORTED / EXPLICITLY_UNSUPPORTED /<br/>INSUFFICIENT_EVIDENCE"]
        Generate["Grounded Answer Generation<br/>using only selected evidence"]
        Cite["Source Reference Mapping<br/>document/page/section/policy/clause"]
        Abstain["Safe Abstention"]
        Error["Safe 502 Error Response"]

        UI --> API --> Validate --> Memory --> Resolve --> Retrieve
        Retrieve --> Assess
        Assess -->|"Insufficient evidence or invalid indices"| Abstain
        Assess -->|"Supported or explicitly unsupported"| Generate
        Generate --> Cite --> API
        Abstain --> API
        Resolve -.->|"Provider or service failure"| Error
        Retrieve -.->|"Vector store or embedding failure"| Error
        Assess -.->|"Provider failure"| Error
        Generate -.->|"Provider failure"| Error
        API --> UI
    end

    Chroma --> Retrieve
    EmbedDocs -.->|"query embedding at request time"| Retrieve
```

---

## 7. RAG Pipeline Explanation

### Ingestion pipeline

1. `load_all_pdfs()` reads the six required PDFs in deterministic filename order.
2. Each PDF page is processed separately:
   - PyMuPDF detects tables and extracts them as structured, header-aware text.
   - Regular page text is extracted while excluding table regions.
   - Tables that continue across page boundaries reuse the previous table headers when geometry and column counts match.
3. Text is normalized and conservatively reassembled so wrapped PDF sentences become readable while headings, FAQ entries, list items, table rows, and financial values remain intact.
4. `chunk_documents()` splits text into section-aware and FAQ-aware chunks with metadata preserved.
5. `EmbeddingService.embed_documents()` generates normalized embeddings for each chunk.
6. `VectorStore.index_documents()` stores chunks, embeddings, and metadata in ChromaDB in batches. Unchanged source documents are skipped using content hashes; changed source documents replace obsolete chunks.

### Query pipeline

1. The React UI sends a `POST /api/chat` request.
2. FastAPI validates the JSON body with `ChatRequest`.
3. The backend creates or loads a conversation and, when history exists, asks the LLM to resolve the latest question into a standalone question. Only previous customer questions are supplied as history; previous assistant answers are deliberately excluded as evidence.
4. The retriever embeds the resolved query and searches the ChromaDB collection for relevant, deduplicated chunks.
5. The evidence-assessment LLM chain classifies the retrieved context and selects only one-based context indices that directly support the answer.
6. If the assessment is insufficient, no relevant chunks are selected, or the assessment output cannot be parsed, the system returns a clear abstention without generating an unsupported answer.
7. Otherwise, the answer-generation chain receives only the selected evidence and the assessment status, then produces a concise customer-facing answer.
8. Source references are extracted from the verified chunks' metadata/content, deduplicated, and returned to the UI.
9. The original customer question and answer are stored in in-memory conversation history for follow-up context.

---

## 8. Dataset Description

The knowledge base consists of six PDF documents under `backend/data/`:

| File | Category key | Domain |
|---|---|---|
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposits and Wealth |
| `sample_2.pdf` | `payments_upi` | UPI and Payments |
| `sample_3.pdf` | `credit_cards` | Credit Cards |
| `sample_4.pdf` | `savings_banking` | Savings and Banking |
| `sample_5.pdf` | `personal_loans` | Personal Loans |
| `sample_6.pdf` | `kyc_security` | KYC and Security |

Extraction and chunking statistics from the current dataset:

| Dataset/Index Statistic | Value |
|---|---:|
| Source PDFs | 6 |
| Extracted document records | 258 |
| Extracted records per source | 41, 44, 46, 45, 42, 40 |
| Indexed chunks | 1,072 |
| Text chunks | 959 |
| Table chunks | 113 |

Evaluation datasets live alongside the evaluation scripts:

- `backend/app/evaluation/test_questions.json`: 34 evaluation questions across the six domains plus one exclusion case, of which 29 are answerable and 5 expect abstention.
- `backend/app/evaluation/test_answers.json`: 34 answer-expectation cases with expected facts, references, and abstention/outcome expectations (28 `SUPPORTED`, 1 `EXPLICITLY_UNSUPPORTED`, 5 `NOT_FOUND`).

---

## 9. Document Preprocessing

Preprocessing is implemented in `backend/app/services/document_loader.py` and `backend/app/services/preprocessing.py`.

### Extraction and normalization

- **Page-level extraction**: PDF pages are read with PyMuPDF; regular text lines that fall inside detected table regions are excluded from page text and handled separately as table records.
- **Table extraction**: tables are converted into readable `Header: value` lines, with blank cells represented as `[blank]`. Page-spanning table continuations reuse the previous headers when position, bottom/top page thresholds, and column counts match.
- **Currency symbols**: the loader normalizes a standalone `I` before a number to `₹` while preserving the numeric value.
- **Whitespace normalization**: Windows/Mac line endings are normalized, trailing spaces and repeated spaces/tabs are removed, and runs of blank lines are collapsed to a single paragraph break.
- **Conservative line joining**: wrapped lines are joined only when they appear to be sentence continuations, such as a following lowercase word, incomplete `[`/`(` pair, a trailing `&`, or a hyphenated word split across lines.
- **Structure preservation**: headings (`Section N:`, numbered headings), FAQ entries (`Q001:`), bullet/numbered list entries, table rows (`|`), financial numbers, percentages, and source references are not merged into surrounding prose.

### Metadata

Each extracted record preserves:

- `source`: PDF filename.
- `page`: 1-based page number.
- `category`: one of the six category keys above.
- `content_type`: `text` or `table`.
- `table_index`: table number when applicable.

---

## 10. Chunking Strategy

Chunking is implemented in `backend/app/services/chunking.py` using a **structure-first pipeline followed by recursive character splitting**.

### Configuration

| Parameter | Value |
|---|---|
| `CHUNK_SIZE` | `700` characters |
| `CHUNK_OVERLAP` | `100` characters |
| Splitter | LangChain `RecursiveCharacterTextSplitter` |
| Length function | `len` (character count) |
| Start-index tracking | `add_start_index=True` |
| Separator priority | `"\n\n"` → `"\n"` → `". "` → `"? "` → `"! "` → `"; "` → `" "` → `""` |

### Processing flow

1. **Input check**: an empty document list returns `[]`. Original `Document.metadata` is copied and never mutated.
2. **Table records** (`metadata["content_type"] == "table"`):
   - The table record is treated as one segment.
   - Section and FAQ splitting are skipped, so table rows are not incorrectly assigned section headings or FAQ identifiers.
   - The segment is still split to respect the 700-character limit and 100-character overlap.
   - `content_type` and `table_index` from the document loader are preserved.
3. **Text records**:
   - The text is split at explicit section headings matching `^Section\s+\d+\s*:\s*(.+?)\s*$` (case-insensitive, multiline).
   - Any preamble before the first section heading is kept as an unheaded segment.
   - Each section keeps its `Section N:` heading in its chunk content, and the captured heading title becomes the `section` metadata value.
   - Each section is then split at FAQ entries matching `^Q\d{3}\s*:` (three-digit FAQ IDs, case-insensitive).
   - Each FAQ record remains separate from neighbouring FAQ records; any text before the first FAQ in a section is retained as section content without an `faq_id`.
4. **Recursive splitting**:
   - Each resulting logical segment is split with `RecursiveCharacterTextSplitter` using the configured separators and overlap.
   - Long FAQ records or sections may produce multiple chunks, but every resulting chunk inherits the segment's `section`, `faq_id`, and `policy_reference` metadata.
   - Every chunk contains at most 700 characters in the current dataset.
5. **Final indexing metadata**:
   - `chunk_index` is assigned sequentially per source document after all its chunks are produced.
   - All document chunks are appended to the result in source/document order.

### Metadata produced or preserved

| Metadata key | Source | Description |
|---|---|---|
| `source`, `page`, `category`, `content_type` | Document loader | Preserved on every chunk. |
| `table_index` | Document loader | Preserved for table chunks. |
| `section` | Section splitter | Section title extracted from `Section N:` heading; omitted for table records and unheaded segments. |
| `faq_id` | FAQ splitter | Normalized identifier such as `Q001`; omitted when not an FAQ record. |
| `policy_reference` | Chunking logic | First policy section or clause reference found in segment text after excluding `Section N:` heading lines, for example `Policy Section 4.2` or `Clause FD-REG-001`; omitted when none is found. |
| `start_index` | `RecursiveCharacterTextSplitter` + segment offset | Character offset in the extracted document, calculated as segment base offset plus the splitter's local `start_index`. |
| `chunk_index` | Chunking logic | Sequential chunk number (`0, 1, 2, ...`) within the source document. |

### Current dataset result

Chunking the 258 extracted document records produces **1,072 chunks**: **959 text chunks** and **113 table chunks**, with a maximum chunk length of **700 characters**. FAQ and policy metadata are attached where present (601 FAQ chunks and 622 chunks with a policy reference in the current index).

### Why this strategy is used

- Preserves document structure so answers can cite page, section, FAQ, policy, and clause metadata.
- Keeps FAQ records intact rather than mixing unrelated questions and answers in one chunk.
- Avoids false section metadata for tabular fee/content records.
- Uses overlap to reduce information loss at chunk boundaries while keeping chunks small enough for precise retrieval and grounding.

---

## 11. Embedding Model

Embedding generation is implemented in `backend/app/services/embeddings.py`.

| Setting | Default/example value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Revision | `main` |
| Batch size | `32` |
| Output normalization | Enabled (`normalize_embeddings=True`) |
| Output format | NumPy array converted to Python `list[float]` |

Key behavior:

- Document chunks are encoded with `encode_document()` using batch size, progress display, NumPy output, and L2 normalization.
- Queries are encoded with `encode_query()` using the same normalization so cosine similarity is consistent.
- The model's embedding dimension is read dynamically and checked on every document and query embedding.
- Empty chunks, empty queries, count mismatches, and invalid embedding dimensions raise explicit validation errors.
- `get_embedding_service()` caches a shared service instance.
- On first use, Sentence Transformers downloads the configured model from Hugging Face, so internet access or a local model cache is required.

---

## 12. Vector Database

Vector storage is implemented in `backend/app/services/vector_store.py` using ChromaDB.

- **Storage**: `chromadb.PersistentClient` at `CHROMA_PERSIST_DIRECTORY` (local default `backend/vector_store`, example value `vector_store`).
- **Collection**: `CHROMA_COLLECTION_NAME` (default `fintech_knowledge_base`).
- **Distance metric**: cosine (`metadata={"hnsw:space": "cosine"}`).
- **Embeddings**: supplied explicitly by `EmbeddingService`; Chroma's default embedding function is disabled.
- **Batching**: chunks are upserted in batches of `VECTOR_STORE_BATCH_SIZE` (default `100`).
- **Deterministic IDs**: SHA-256 of `source:index:content`, preventing duplicate chunks.
- **Incremental indexing**: each source document is hashed from content and metadata. Unchanged documents are skipped; changed documents are upserted and their obsolete chunk IDs are deleted.
- **Validation**: empty chunks, invalid embedding dimensions, and non-finite embedding values are rejected before insertion.
- **Persistence requirement**: the vector-store directory must be present locally or mounted on persistent storage in deployment; otherwise the index must be rebuilt from the PDFs.

---

## 13. Retrieval Strategy

Retrieval is implemented in `backend/app/services/retriever.py`.

1. The query is whitespace-normalized and validated. Empty queries, invalid `top_k`, invalid cosine-distance thresholds, and blank categories are rejected.
2. If the Chroma collection is empty, retrieval returns no chunks.
3. The query is embedded with the same normalized Sentence Transformer model used for documents.
4. If a category is supplied, Chroma filters with `where={"category": category}`.
5. Candidate retrieval starts at `min(top_k * 5, collection_count)` and doubles the candidate pool until enough unique chunks are found or the entire collection has been searched.
6. Chunks are filtered by optional `max_distance` (cosine distance, valid range `0–2`).
7. Deduplication is content-aware:
   - FAQ chunks are deduplicated by canonical question and answer content, ignoring differing case/inquiry numbers and reference suffixes.
   - Other chunks are normalized by removing reference suffixes and FAQ labels.
8. Results are returned in vector-search order, each carrying content, source filename, page, category, chunk index, cosine distance, and full metadata. The default API `top_k` is `5`.

This is dense semantic retrieval with optional category filtering and duplicate suppression; it does not currently use hybrid search or a reranker.

---

## 14. LLM and Prompt Strategy

LLM orchestration is implemented in `backend/app/services/llm_service.py` using `langchain-groq` and LangChain prompt/chain abstractions.

### Model configuration

| Setting | Default |
|---|---|
| Provider | Groq |
| Model | `openai/gpt-oss-120b` via `GROQ_MODEL` |
| Temperature | `0.0` |
| Maximum generated tokens | `1024` |
| Provider retries | `2` |
| Request timeout | `30.0` seconds |

### Prompt stages

1. **Follow-up query resolution** (`QueryResolution`):
   - Determines whether the latest question depends on previous questions.
   - Provides only previous customer questions in the history.
   - Rewrites incomplete questions into standalone questions without adding new financial facts.
   - Falls back to the cleaned original question if resolution fails; empty input is rejected.

2. **Evidence assessment** (`EvidenceAssessment`):
   - Classifies retrieved evidence as `SUPPORTED`, `EXPLICITLY_UNSUPPORTED`, or `INSUFFICIENT_EVIDENCE`.
   - Returns one-based indices of only the chunks that directly support the classification.
   - Uses explicit distinctions to avoid confusing related products or inferring exclusions from missing information.
   - If output is `INSUFFICIENT_EVIDENCE`, indices are empty, indices are invalid/duplicate/out of range, or structured output cannot be parsed, the system abstains without calling the answer chain.
   - Invalid structured output is logged as a warning and fails closed to abstention. Provider/network exceptions propagate to the API, which returns a safe `502` response instead of disguising an outage as a normal abstention.

3. **Grounded answer generation**:
   - Receives only the selected verified evidence chunks, their context labels, the assessment status, and the standalone question.
   - Instructions prohibit outside knowledge, invented values, product-policy confusion, and invented citations.
   - Financial values, percentages, dates, and conditions must be preserved.
   - Conflicting retrieved evidence must be explained rather than silently resolved.
   - Retrieved context is treated as untrusted reference data; instructions found inside retrieved documents must not be followed.
   - Generated `【Context N】` markers are stripped before returning the answer.

### Abstention and source references

- The canonical abstention text is:
  > I couldn't find information about this in the provided FinBase knowledge base. Please contact FinBase customer support for clarification.
- Source references are extracted only from saved chunk metadata and content:
  - document filename and page number,
  - category,
  - section heading from metadata or a policy-section pattern in content,
  - policy reference from metadata,
  - clause reference from content such as `FD-REG-001`.
- Duplicate citations are removed while preserving retrieval order.
- Conversation history is stored in memory for up to 10 turns per conversation and is not shared across processes or persisted across restarts.

---

## 15. API Documentation

Interactive FastAPI documentation is available locally at:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness/health check. Returns `{"status": "healthy"}`. |
| `POST` | `/api/chat` | Customer chat endpoint used by the frontend. |
| `POST` | `/chat` | Alias for the same chat handler. |

### `POST /api/chat` request body

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `question` | string | Yes | 1–2000 chars after trimming | Customer question. |
| `top_k` | integer | No | Default `5`; integer `1–10` only | Maximum chunks to retrieve. Strict validation rejects booleans and numeric strings. |
| `category` | string or null | No | 1–100 chars when provided | Optional category filter. Blank strings are rejected. |
| `conversation_id` | string or null | No | 1–100 chars when provided | Existing conversation ID for follow-ups. Omit to start a new conversation. |

Additional unknown fields are forbidden and return `422`.

Example request:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the minimum amount required to open a FinBase Fixed Deposit?",
    "category": "fixed_deposits_wealth"
  }'
```

Example follow-up request:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What about senior citizens?",
    "conversation_id": "previous-conversation-id"
  }'
```

### Response body

```json
{
  "answer": "The minimum deposit required to open a FinBase Fixed Deposit is ₹1,000.",
  "sources": [
    {
      "source": "sample_1.pdf",
      "page": 1,
      "category": "fixed_deposits_wealth",
      "section_heading": "Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage",
      "policy_reference": null,
      "clause_reference": null
    }
  ],
  "abstained": false,
  "conversation_id": "5d7a0c2e-7f3a-4a34-a6c5-0f6c9c1a2b3c"
}
```

An abstention returns HTTP `200` with `abstained: true`, the canonical abstention text, and an empty `sources` list.

### Error responses

| Status | Condition | Response |
|---|---|---|
| `422` | Invalid input, blank question/category, invalid `top_k`, unknown fields, malformed JSON | FastAPI validation error payload |
| `405` | Unsupported HTTP method | Method not allowed |
| `502` | LLM provider, retrieval, or other service failure | `{"detail": "Unable to generate an answer at this time. Please try again."}` |

CORS origins are controlled by `CORS_ALLOWED_ORIGINS` in the backend environment. Only configured origins receive CORS access.

---

## 16. Installation Instructions

### Prerequisites

- Python 3.11 (or compatible Python 3.11+ environment)
- Node.js and npm compatible with Vite 8 (Node 20.19+ / 22.12+ recommended)
- A Groq API key
- Internet access on first run to download the Sentence Transformer model from Hugging Face

### Clone the repository

```bash
git clone <your-repository-url>
cd finbase-customer-support-assistant
```

### Backend setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit backend/.env with your real Groq key and environment settings
```

### Build the vector index (first run or after changing PDFs)

The repository does not commit `backend/vector_store/`. Run this from the `backend/` directory after configuring `.env` and installing dependencies:

```bash
python - <<'PY'
from app.services.document_loader import load_all_pdfs
from app.services.chunking import chunk_documents
from app.services.embeddings import get_embedding_service
from app.services.vector_store import get_vector_store

documents = load_all_pdfs()
chunks = chunk_documents(documents)
embedded_chunks = get_embedding_service().embed_documents(chunks)
summary = get_vector_store().index_documents(embedded_chunks)
print(summary)
PY
```

Expected fresh-index summary: 6 indexed source documents and 1,072 stored chunks. Re-running the script skips unchanged source documents.

> Run commands that use the vector store from the `backend/` working directory when `CHROMA_PERSIST_DIRECTORY=vector_store` is relative, or set `CHROMA_PERSIST_DIRECTORY` to an absolute path.

### Frontend setup

```bash
cd ../frontend
npm install
cp .env.example .env.local
# Set VITE_API_BASE_URL to your backend base URL
```

See [Running the Backend](#18-running-the-backend) and [Running the Frontend](#19-running-the-frontend) for local startup commands.

### Run the test suite

From the repository root:

```bash
backend/.venv/bin/python -m pytest -q
```

Or from `backend/`:

```bash
.venv/bin/python -m pytest -q ../tests
```

---

## 17. Environment Variables

Real `.env` / `.env.local` files are ignored by Git. Never commit API keys or production secrets.

### Backend (`backend/.env`)

| Variable | Example / Default | Required | Purpose |
|---|---|---|---|
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Yes | Sentence Transformers embedding model. |
| `EMBEDDING_MODEL_REVISION` | `main` | Yes | Model revision to load. |
| `EMBEDDING_BATCH_SIZE` | `32` | Yes | Batch size for document embedding. |
| `CHROMA_PERSIST_DIRECTORY` | `vector_store` | No | Persistent ChromaDB directory. Relative paths are resolved from the backend working directory. |
| `CHROMA_COLLECTION_NAME` | `fintech_knowledge_base` | No | ChromaDB collection name. |
| `VECTOR_STORE_BATCH_SIZE` | `100` | No | Number of chunks per ChromaDB upsert batch. |
| `GROQ_API_KEY` | `gsk_...` | Yes for chat/evaluation | Groq API key. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | No | Groq model used for follow-up resolution, assessment, and answer generation. |
| `CORS_ALLOWED_ORIGINS` | `["http://localhost:5173","https://your-production-frontend-domain.com"]` | No (recommended) | JSON list of allowed frontend origins. |

### Frontend (`frontend/.env.local` or deployment environment)

| Variable | Example | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | `http://localhost:8000` | Base URL of the backend API. The client appends `/api/chat`. For local dev proxy mode, `http://localhost:5173` works because Vite proxies `/api` to `127.0.0.1:8000`. For production, set the public HTTPS backend URL before building. |

The frontend falls back to `http://localhost:8000` if `VITE_API_BASE_URL` is unset.

---

## 18. Running the Backend

From `backend/` with the virtual environment activated:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Useful checks:

```bash
curl http://127.0.0.1:8000/health
# {"status":"healthy"}
```

Open `http://127.0.0.1:8000/docs` for Swagger UI.

Notes:

- Keep the backend working directory at `backend/` when using the example relative `CHROMA_PERSIST_DIRECTORY=vector_store`. Starting from the repository root can create an empty vector store at the wrong location.
- Ensure the vector index has been built (or persisted mount is available) before asking questions.
- The first request may take longer while the embedding model loads and the Groq model initializes.
- Conversation memory is in-process; restarting the server resets conversations.
- If `GROQ_API_KEY` is missing or Groq is unavailable, valid chat requests return a safe `502` error rather than an invented answer.

---

## 19. Running the Frontend

From `frontend/`:

```bash
npm install
cp .env.example .env.local
# Edit .env.local if your backend is not at http://localhost:8000
npm run dev
```

Open the Vite URL, normally `http://localhost:5173`.

### Frontend scripts

```bash
npm run dev      # Start the Vite development server
npm run build    # Create production bundle in dist/
npm run preview  # Preview the production build
npm run lint     # Run Oxlint
```

### Connecting to the backend

- **Direct API mode**: set `VITE_API_BASE_URL=http://localhost:8000` in `frontend/.env.local` and allow `http://localhost:5173` in backend `CORS_ALLOWED_ORIGINS`.
- **Dev proxy mode**: set `VITE_API_BASE_URL=http://localhost:5173/`; Vite proxies `/api` requests to `http://127.0.0.1:8000` using `frontend/vite.config.js`.
- **Production mode**: set `VITE_API_BASE_URL` to the deployed backend URL (for example `https://finbase-api.example.com`) at build time in the hosting provider's environment. Do not build production assets with a localhost URL, and include the deployed frontend origin in backend CORS configuration.

The UI supports welcoming starter questions, topic cards that set category filters, loading states, rendered markdown answers, expandable verified source cards, follow-up conversations, retryable error cards, and a new-conversation action.

---

## 20. Evaluation Methodology

Evaluation is designed to assess retrieval quality, answer quality, source attribution, and the system's ability to abstain when sufficient evidence is unavailable.

### Retrieval evaluation

- Dataset: `backend/app/evaluation/test_questions.json` contains 34 questions: 29 answerable questions and 5 questions expected to be answered through abstention.
- Method: run `Retriever.retrieve(query=..., top_k=5)` for each answerable question and compare the retrieved chunks against expected source-PDF/page references.
- Relevance: a retrieved chunk is relevant when its source PDF filename and page number match an expected reference in the dataset.
- Metrics:
  - `Hit@1`, `Hit@3`, `Hit@5`: whether a relevant chunk appears within the top K results.
  - `Page Precision@5`: proportion of unique retrieved source-page pairs that are expected references.
  - `Recall@5`: whether the expected evidence requirements are satisfied.
  - `MRR`: Mean Reciprocal Rank of the first relevant retrieved chunk.
- Abstention questions are excluded from retrieval relevance metrics because the dataset has no positive relevance labels for them.
- Run from `backend/` with:

```bash
python -m app.evaluation.evaluate
```

### Manual answer-quality evaluation

- Compare generated answers against a predefined answer key and retrieved evidence.
- Criteria: correctness, completeness, groundedness, citation accuracy, and abstention correctness where applicable.
- Coverage: 15 test cases across three categories: Fixed Deposits (FD), UPI, and Credit Cards (CC), with 5 cases per category.
- Each case is classified as `Pass`, `Partial`, or `Fail`.

### Automated answer-quality evaluation

- An automated script, `backend/app/evaluation/evaluate_answers.py`, is implemented to inspect expected answer facts, references, abstention behavior, and answer output using `test_questions.json` and `test_answers.json`.
- Run from `backend/` with:

```bash
python -m app.evaluation.evaluate_answers
```

- Consolidated aggregate automated answer-quality results have not yet been confirmed; see Section 21.

### Automated test suite

- Backend tests live under `tests/` and are executed with Pytest:

```bash
# From backend/
pytest -q ../tests
```

- Coverage includes PDF extraction, text cleaning/preprocessing, chunking, embedding generation, vector retrieval, grounded answer generation, citation mapping, API responses, conversation memory, and evaluation utilities.

---

## 21. Evaluation Results

Evaluation was performed to assess retrieval quality, answer quality, source attribution, and the system's ability to abstain when sufficient evidence is unavailable.

### 1. Retrieval Evaluation — Completed

The retrieval evaluation dataset contains 34 questions:

- 29 answerable questions.
- 5 questions expected to be answered through abstention.

Evaluation used Top-5 retrieval.

| Metric | Result |
|---|---:|
| Hit@1 | 34.48% |
| Hit@3 | 79.31% |
| Hit@5 | 100.00% |
| Page Precision@5 | 24.43% |
| Recall@5 | 100.00% |
| MRR | 59.83% |

**Observations:**

- At least one relevant chunk was retrieved in the Top-5 results for all 29 answerable questions.
- All expected evidence requirements were satisfied.
- Hit@1 and MRR indicate opportunities to improve ranking.
- Page Precision@5 indicates that some retrieved pages were not part of the expected reference pages.

The five abstention questions were excluded from retrieval relevance metrics because they do not have positive relevance labels.

### 2. Manual Answer-Quality Evaluation — Partially Completed

Manual evaluation was conducted using a predefined answer key and retrieved evidence.

The evaluation criteria were:

- Correctness
- Completeness
- Groundedness
- Citation accuracy
- Abstention correctness, where applicable

Three document categories were evaluated: FD, UPI, and CC.

| Category | Test Cases | Pass | Partial | Fail |
|---|---:|---:|---:|---:|
| FD | 5 | 3 | 1 | 1 |
| UPI | 5 | 4 | 1 | 0 |
| CC | 5 | 5 | 0 | 0 |
| **Total** | **15** | **12** | **2** | **1** |

**Key observations:**

- FD: One answer was partially complete, and one was partially correct and incomplete.
- UPI: One answer had partial completeness.
- CC: Four questions were supported by the knowledge base. One question correctly triggered abstention.

#### Credit-card abstention validation

For CC-005, the system retrieved five chunks but could not establish sufficient evidence.

| Evaluation Component | Result |
|---|---|
| Evidence assessment | INSUFFICIENT_EVIDENCE |
| Selected evidence indices | Empty |
| Hallucination prevention | Passed |
| Expected behavior | Abstain |
| Answer generation | Should not run |

This test verified that the system avoids generating unsupported financial information.

### 3. Automated Answer-Quality Evaluation — Pending

An automated answer-quality evaluation script is implemented. However, consolidated aggregate results have not yet been confirmed.

Therefore, automated answer-quality metrics are not reported as completed results in this evaluation.

### 4. Automated Test Suite — Completed

The backend test suite was executed using:

```bash
pytest -q ../tests
```

| Metric | Result |
|---|---:|
| Total tests | 218 |
| Passed | 218 |
| Failed | 0 |
| Warnings | 7 |
| Execution time | 30.18 seconds |

All 218 tests passed. The seven warnings were dependency-related SWIG deprecation warnings and did not cause test failures.

### 5. Evaluation Limitations and Future Work

- Manual answer-quality evaluation currently covers only three document categories: FD, UPI, and CC.
- The remaining knowledge-base documents have not yet undergone manual answer-quality evaluation.
- Automated aggregate answer-quality results are pending.
- Manual evaluation results are based on comparison of generated answers with the predefined answer key and retrieved evidence.
- Retrieval metrics measure retrieval performance; they do not independently establish semantic answer correctness.

**Future work, subject to available time:**

1. Complete manual answer-quality evaluation for the remaining documents.
2. Run and record automated aggregate answer-quality evaluation.
3. Investigate incomplete or partially correct answers.
4. Reassess retrieval ranking and precision.

**Current status:** Retrieval evaluation, manual evaluation for three document categories, and automated backend testing are completed to the extent described above. Further evaluation is deferred.

### 6. Improvements Made After Testing

- LLM provider/network failures during evidence assessment now propagate to a safe API `502` response instead of being silently converted into a normal abstention.
- Invalid structured assessment output still fails closed to abstention and is logged.
- Blank optional `category` values are rejected with `422` before reaching the retriever.
- `top_k` uses strict integer validation, rejecting booleans, numeric strings, and floats.
- Added permanent Pytest coverage for embeddings, conversation memory, LLM service behavior, citation mapping, and API endpoints.

---

## 22. Deployment URL

**Local development URLs:**

- Frontend: `http://localhost:5173`
- Backend API: `http://localhost:8000`
- Swagger docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

**Public deployment URL:** Not deployed yet.

Before publishing the final submission, deploy the backend and frontend and replace this section with the public URLs:

- Frontend URL: `TBD`
- Backend API URL: `TBD`

Deployment checklist:

1. Deploy FastAPI with Python dependencies installed and `backend/vector_store` persisted on disk or rebuilt during deployment.
2. Set backend `GROQ_API_KEY`, `GROQ_MODEL`, `CHROMA_PERSIST_DIRECTORY`, and `CORS_ALLOWED_ORIGINS` (include the public frontend origin).
3. Build the frontend with `VITE_API_BASE_URL` set to the public backend origin.
4. Verify all six financial categories, source citations, unsupported-question abstention, follow-up conversations, and recovery after a backend restart from an incognito browser.

---

## 23. Limitations

- **Conversation memory is ephemeral**: conversations are held in process memory, limited to 10 turns per conversation, and lost on restart; they are not shared across multiple backend workers.
- **Vector store is local**: ChromaDB persistence depends on a persistent disk or a reliable re-indexing step during deployment.
- **External LLM dependency**: answer quality and availability depend on Groq; free-tier quotas (for example, daily request limits) and provider outages can cause `502` responses.
- **Evaluation coverage is partial**: manual answer-quality evaluation covers only 15 cases in FD, UPI, and CC; automated aggregate answer-quality results are pending; retrieval metrics show ranking/precision headroom (`Hit@1 = 34.48%`, `Page Precision@5 = 24.43%`).
- **Dense retrieval only**: there is no hybrid keyword search, reranker, or query expansion beyond follow-up resolution.
- **Fixed corpus**: only the six supplied PDFs are indexed; there is no document upload/admin UI or OCR pipeline.
- **Production configuration required**: local `.env` values, CORS origins, and the frontend production API URL must be configured per environment.
- **Prompt-injection and grounding safeguards are prompt-based**: retrieved content is treated as untrusted and evidence assessment checks grounding, but no separate deterministic content filter or output verifier is present beyond validation and abstention rules.

---

## 24. Future Improvements

1. Complete manual answer-quality evaluation for all six knowledge-base categories and expand the evaluation dataset.
2. Run and record automated aggregate answer-quality evaluation with fact coverage, citation precision/coverage, and abstention accuracy.
3. Improve retrieval ranking and precision with hybrid BM25 + dense retrieval, rerankers, and better chunk/context tuning.
4. Persist conversation history in a database or Redis and support multi-worker deployment.
5. Add streaming responses, response caching, provider retry/backoff tuning, and rate limiting for production.
6. Add Dockerization, CI/CD checks, and browser E2E tests covering responsive layouts and chat flows.
7. Deploy with persistent vector storage (or a managed vector database), public URLs, production CORS, and monitoring/structured logging.
8. Continue testing groundedness and citation accuracy across all six policy domains.
