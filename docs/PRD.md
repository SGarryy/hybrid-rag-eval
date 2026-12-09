# Product Requirements Document (PRD): Hybrid RAG & Retrieval Evaluation Engine (`hybrid-rag-eval`)

## 1. Overview & Problem Statement
Standard Retrieval-Augmented Generation (RAG) applications rely exclusively on dense vector embeddings and naive cosine similarity. In technical documentation and engineering workflows, pure vector retrieval suffers from **lexical blindness**: embedding models frequently blur exact identifiers such as error codes (`ERR_409_CONFLICT`), CLI flags (`--max-workers=8`), and version numbers, retrieving topically related but factually wrong passages. Additionally, most RAG prototypes lack quantitative retrieval metrics (`Recall@k`, `MRR`) and hallucinate answers when supporting evidence is missing from the indexed corpus.

**`hybrid-rag-eval`** solves both problems by combining **Dense Vector Search** (`ChromaDB`) and **Sparse Lexical Search** (`BM25Okapi`) via **Reciprocal Rank Fusion (RRF)**, refining candidates with a local **Cross-Encoder Reranker**, enforcing strict `[filename:pX]` citation grounding with deterministic refusal on missing evidence, and providing an automated **3-way evaluation harness** comparing retrieval pipelines head-to-head.

---

## 2. Target Users & Primary Use Cases
1. **Software / Platform Engineer (End User):**
   * Queries pre-loaded technical API, gateway, and incident runbook manuals using natural language or exact error codes.
   * Uploads custom digital `.pdf` or `.md` technical documents through the web UI and asks grounded questions immediately.
   * Inspects exact `[filename:pX]` source citations, RRF scores, and Cross-Encoder relevance logits alongside every answer.
2. **AI / ML Engineer & Technical Reviewer (Evaluator):**
   * Switches live in the UI between **Vector-Only**, **Hybrid (RRF)**, and **Hybrid + Cross-Encoder Reranker** modes to compare retrieval behavior on the same query.
   * Runs the offline evaluation harness (`eval/run_eval.py`) to inspect quantitative `Recall@5`, `MRR`, refusal accuracy, and latency (`ms`) across all three retrieval modes.

---

## 3. Core Functional Requirements

### FR-1: Document Ingestion & Dual Indexing
* Support indexing a built-in corpus of **6–8 realistic technical/API & cloud architecture manuals** (`data/corpus/`) at startup.
* Support live file uploads via `POST /api/upload` for digital `.pdf` (selectable text) and `.md` files up to **10 MB**.
* Split documents into overlapping structure-aware chunks (`~500` characters, `~80` characters overlap) tagged with `doc_id`, `page_num`, and `chunk_index`.
* Persist canonical chunk records on disk (`data/chunks_store.json`) and keep both the **Dense Vector Index (`ChromaDB`)** and **Sparse Lexical Index (`BM25Okapi`)** synchronized across uploads and restarts.
* Reject image-only scanned PDFs (fewer than 30 extracted characters) with a clear `400 Bad Request` error rather than indexing empty chunks.

### FR-2: Two-Stage Hybrid Retrieval & Reranking
* Support three selectable retrieval modes on `POST /api/ask`:
  1. `vector_only`: Top-4 chunks from dense `ChromaDB` cosine similarity search.
  2. `hybrid_rrf`: Top-15 dense candidates + Top-15 `BM25Okapi` candidates fused via Reciprocal Rank Fusion (`k = 60`), returning Top-4.
  3. `hybrid_rerank` *(default)*: Top-15 RRF candidates rescored pairwise `(query, chunk)` by a local `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), returning Top-4.
* Share an identical regex tokenizer (`[a-z0-9_-]+`) across BM25 indexing and querying so error codes, hyphenated flags, and underscores match deterministically.

### FR-3: Grounded Citation Generation & Deterministic Refusal
* Apply a Cross-Encoder relevance threshold (`logit < -2.0` in `hybrid_rerank` mode) to short-circuit unanswerable queries before calling an LLM, immediately returning `"Insufficient evidence in provided documents"`.
* Generate answers using `LLMRouter` (`gemini-3.5-flash-lite` primary $\rightarrow$ `groq/qwen/qwen3.8-27b` failover $\rightarrow$ deterministic extractive fallback returning the top verified chunk if both APIs fail).
* Require inline `[filename:pX]` citations for every factual claim and prohibit external knowledge injection.

### FR-4: Offline 3-Way Evaluation Harness
* Provide `eval/benchmark_queries.json` containing **25–30 curated test queries** split across:
  * Conceptual architecture questions
  * Exact error-code / CLI-flag lookups
  * Multi-chunk synthesis questions
  * Unanswerable out-of-scope trap questions
* Provide `eval/run_eval.py` to evaluate `vector_only`, `hybrid_rrf`, and `hybrid_rerank` and output a `pandas` comparison table reporting **`Recall@5`**, **`MRR` (Mean Reciprocal Rank)**, **Refusal Accuracy (%)**, and **Mean Retrieval + Rerank Latency (ms)**.

### FR-5: Lightweight Single-Page Web UI
* Serve a clean single-page interface (`frontend/index.html`) featuring:
  * Indexed document list + `.pdf` / `.md` upload widget
  * Live retrieval mode selector (`Vector-Only` vs. `Hybrid RRF` vs. `Hybrid + Reranker`)
  * Cited answer display with provider/latency badges and expandable Top-4 evidence cards showing `RRF` and `Cross-Encoder` scores

---

## 4. Security & Reliability Requirements
* **Path Traversal Prevention:** Sanitize uploaded filenames via `Path(filename).name`, prefix with a UUID slug, and validate path containment inside `data/uploads/`.
* **File Validation & Size Caps:** Enforce a `10 MB` upload cap, `.pdf`/`.md` extension allowlist, and `%PDF-` magic-byte verification.
* **Indirect Prompt Injection Isolation:** Wrap retrieved chunks inside `<context>...</context>` XML delimiters and instruct the LLM to treat context strictly as untrusted reference text.
* **Thread-Safe Index Mutations:** Guard `ChromaDB` upserts and `BM25` rebuilds with a `threading.Lock()` so concurrent requests cannot corrupt shared index state.

---

## 5. Non-Goals (Out of Scope)
* User authentication, multi-tenant isolation, and JWT RBAC (the service operates as a single-tenant internal engineering knowledge base).
* Optical Character Recognition (OCR) for scanned image-only PDFs.
* Heavy orchestration frameworks (`LangChain`, `LlamaIndex`); all retrieval, RRF fusion, reranking, and evaluation metrics are implemented directly in transparent, modular Python classes.

---

## 6. Success Criteria
1. `hybrid_rerank` demonstrates measurably higher `Recall@5` and `MRR` than `vector_only` on the 25–30 query benchmark (especially on exact error-code and CLI-flag queries).
2. Unanswerable trap queries achieve $\ge 90\%$ refusal accuracy without hallucinated citations.
3. All unit and security `pytest` tests pass (`RRF` math, `BM25` exact matching, path-traversal rejection, and upload validation).