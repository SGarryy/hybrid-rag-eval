# `hybrid-rag-eval` — Hybrid Dense + BM25 + Cross-Encoder RAG & Evaluation Engine

A transparent, modular Python Retrieval-Augmented Generation (RAG) engine and 3-way evaluation benchmark comparing **Dense Vector Search** (`ChromaDB`), **Sparse Lexical Search** (`BM25Okapi`) fused with **Reciprocal Rank Fusion (`k=60`)**, and **Two-Stage Cross-Encoder Reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with deterministic refusal gating and strict `[filename:pX]` citation grounding.

Built with plain, readable Python OOP classes (`DocumentIngestor`, `HybridRetriever`, `CrossReranker`, `LLMRouter`, `HybridRAGPipeline`, `RAGEvaluator`)—zero `LangChain`/`LlamaIndex` abstraction layers.

---

## Architecture Overview

```mermaid
flowchart LR
    Docs["Corpus & Uploads (.pdf / .md)"] --> Ing["DocumentIngestor (500/80 chunks, Lock)"]
    Ing --> Store["data/chunks_store.json"]
    Ing --> Chroma["ChromaDB Dense (all-MiniLM-L6-v2)"]
    Ing --> BM25["BM25Okapi Sparse ([a-z0-9_-]+)"]
    Query["User Query"] --> Ret["HybridRetriever"]
    Chroma --> Ret
    BM25 --> Ret
    Ret -->|"Top-15 Dense + Top-15 BM25 -> RRF (k=60)"| Rerank["CrossReranker (ms-marco-MiniLM-L-6-v2)"]
    Rerank -->|"top_score < -2.0"| Refuse["Early Refusal: Insufficient evidence"]
    Rerank -->|"top_score >= -2.0 (Top-4)"| Router["LLMRouter (Gemini -> Groq -> Extractive Fallback)"]
    Router --> Answer["Cited Answer [filename:pX] + Evidence Scores"]
```

---

## Live 3-Way Evaluation Benchmark (`eval/run_eval.py`)

Evaluated across **28 curated queries** (`eval/benchmark_queries.json`: conceptual architecture, exact error-code / CLI-flag lookups, multi-chunk synthesis, and 5 out-of-scope unanswerable traps) over the 7 built-in technical manuals (`63` chunks):

| Mode | Recall@5 | MRR | Refusal Accuracy (%) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `vector_only` | `0.9565` | `0.8420` | `0.0%` | `19.83` |
| `hybrid_rrf` | `0.9565` | `0.8514` | `0.0%` | `21.75` |
| **`hybrid_rerank`** | **`1.0000`** | **`0.9783`** | **`100.0%`** | `425.73` |

**Key Takeaways:**
- Adding BM25 + RRF improves `MRR` over pure dense search (`0.8420 -> 0.8514`) by preserving exact tokens like `ERR_409_CONFLICT` and `--max-workers=8` with the shared `[a-z0-9_-]+` regex tokenizer.
- Adding the local Cross-Encoder second stage (`hybrid_rerank`) pushes `Recall@5` to **`1.0000`**, jumps `MRR` to **`0.9783`**, and achieves **`100.0%` Refusal Accuracy** via the `< -2.0` logit gate before invoking any remote LLM.

---

## Default Models & Configuration

Configured via `.env` (see `.env.example`):

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary grounded answer generator (`google-genai` + `tenacity` retries) |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Secondary failover LLM provider (`groq`) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local 384-d dense embeddings for `ChromaDB` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local pairwise `(query, chunk)` Cross-Encoder reranker |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | Structure-aware overlapping chunk window |
| `TOP_K_CANDIDATES` / `TOP_K_FINAL` | `15` / `4` | First-stage candidate pool & final grounded context budget |
| `RERANK_THRESHOLD` | `-2.0` | Cross-Encoder logit floor for early out-of-scope refusal |
| `MAX_UPLOAD_MB` | `10` | Maximum `.pdf` / `.md` upload payload size |

---

## Security & Reliability Controls

- **Path Traversal Prevention:** Uploaded filenames are sanitized with `Path(filename.replace("\\", "/")).name`, prefixed with an 8-character UUID hex slug, and verified to reside inside `data/uploads/`.
- **Upload Validation:** Enforces `.pdf`/`.md` extension allowlist, `10 MB` streaming size cap (`413`), `%PDF-` magic-byte verification, and scanned/image-only PDF rejection (`< 30` extracted characters -> `400 Bad Request`).
- **Prompt Injection Isolation:** Retrieved chunks are wrapped inside `<context>...</context>` XML delimiters and treated strictly as untrusted reference text.
- **Thread-Safe Index Mutations:** `threading.Lock()` guards `data/chunks_store.json` writes, `ChromaDB` upserts, and `BM25Okapi` index rebuilds.

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY and/or GROQ_API_KEY in .env (or leave blank to use deterministic extractive fallback)
```

### 2. Run the Web UI & FastAPI Server
```bash
uvicorn api.main:app --reload
```
Open `http://127.0.0.1:8000` to upload `.pdf`/`.md` manuals, toggle live between `vector_only`, `hybrid_rrf`, and `hybrid_rerank`, and inspect per-chunk Dense, BM25, RRF, and Cross-Encoder scores.

### 3. Run Unit & Security Tests
```bash
pytest -v
```

### 4. Run the 3-Way Evaluation Benchmark
```bash
python eval/run_eval.py
```

---

## Project Structure

```text
hybrid-rag-eval/
├── api/main.py                  # FastAPI routes, lifespan startup, static UI serving
├── rag/
│   ├── config.py                # .env loader & retrieval/security constants
│   ├── models.py                # Pydantic schemas & chunk contracts
│   ├── ingestor.py              # DocumentIngestor (validation, chunking, persistence)
│   ├── retriever.py             # HybridRetriever (ChromaDB + BM25Okapi + RRF k=60)
│   ├── reranker.py              # CrossReranker + < -2.0 refusal gate
│   ├── llm_client.py            # LLMRouter (Gemini -> Groq -> extractive fallback)
│   └── pipeline.py              # HybridRAGPipeline (<context> isolation & citations)
├── data/corpus/                 # 7 technical API, gateway, webhook, queue, K8s, PG & OTel manuals
├── eval/
│   ├── benchmark_queries.json   # 28 curated test queries (conceptual, exact codes, synthesis, traps)
│   └── run_eval.py              # RAGEvaluator 3-way comparison harness
├── frontend/index.html          # Single-page Tailwind UI with mode toggle & score inspector
├── tests/
│   ├── test_retrieval.py        # Tokenizer, RRF math, BM25 rescue, reranker & router tests
│   └── test_security.py         # Path traversal, magic bytes, scanned PDF & API tests
├── docs/                        # PRD.md and TECH_SPEC.md
├── .env.example
├── requirements.txt
└── README.md
```
