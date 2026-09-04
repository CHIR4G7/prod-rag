# Corrective RAG (CRAG) Pipeline Architecture & Strategy Trade-offs

This document outlines the architecture, execution lifecycle, and design trade-offs evaluated for the **Corrective RAG (CRAG)** agent in `prod-rag`.

---

## 1. System Architecture & Flowchart

```
                        ┌────────────────────────┐
                        │       USER QUERY       │
                        └───────────┬────────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   [1. input_guard]   │
                         │   Security Check &   │
                         │     Sanitization     │
                         └──────────┬───────────┘
                                    │
                         Is prompt safe to run?
                                    │
                    ┌───────────────┴───────────────┐
             [Blocked]                              [Continue]
                    ▼                               │
          ┌────────────────────┐                    ▼
          │ Return Error/Notes │        ┌─────────────────────────┐
          │  (Terminates early)│        │     [2. retrieve]       │
          └────────────────────┘        │ • Hybrid Search (RRF)   │
                                        │   (Vector + BM25)       │
                                        │ • EmbeddingsFilter      │
                                        │   (Cosine Threshold)    │
                                        └───────────┬─────────────┘
                                                    │
                                                    ▼
                                        ┌─────────────────────────┐
                                        │  [3. rerank_documents]  │
                                        │ • LLM Grader evaluates  │
                                        │   relevance of chunks   │
                                        │ • Sets needs_rewrite    │
                                        └───────────┬─────────────┘
                                                    │
                                     Do documents need rewrite?
                                (needs_rewrite && retry < max_retries)
                                                    │
                                    ┌───────────────┴───────────────┐
                             [Yes: Rewrite]                   [No / Max Retries]
                                    │                               │
                                    ▼                               │
                       ┌─────────────────────────┐                  │
                       │    [4. rewrite_query]   │                  │
                       │ • Reformulates/expands  │                  │
                       │   vague user queries    │                  │
                       │ • retry_count += 1      │                  │
                       └────────────┬────────────┘                  │
                                    │                               │
                                    └──────► (Loop back to 2)       │
                                                                    ▼
                                                        ┌────────────────────────┐
                                                        │     [5. generate]      │
                                                        │ LLM creates answer     │
                                                        │ grounded in context    │
                                                        └───────────┬────────────┘
                                                                    │
                                                                    ▼
                                                        ┌────────────────────────┐
                                                        │   [6. output_guard]    │
                                                        │ Safety & PII filter    │
                                                        │ verification           │
                                                        └───────────┬────────────┘
                                                                    │
                                                                    ▼
                                                        ┌────────────────────────┐
                                                        │      FINAL ANSWER      │
                                                        └────────────────────────┘
```

---

## 2. Pipeline Execution Steps

| Step | Component | Input | Responsibility / Logic | Output / Destination |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `input_guard` | `state["query"]` | Runs prompt injection and security sanity checks via `security_pipeline`. | • Blocked $\rightarrow$ `END`<br>• Clean $\rightarrow$ `retrieve` |
| **2** | `retrieve` | `query`, `documents` filter | • Hybrid Retrieval combining Vector Search and BM25 using Reciprocal Rank Fusion (RRF).<br>• `EmbeddingsFilter` drops low-similarity chunks using `settings.embeddings_filter_threshold`. | `retrieved_docs: list[Document]` |
| **3** | `rerank_documents` | `retrieved_docs`, `query` | Uses LLM Grader (`GradeDocument`) on each chunk. Sets `needs_rewrite = True` if 0 chunks are evaluated as relevant or if retrieval returned empty. | Evaluates conditional routing `route_after_rerank` |
| **4** | `rewrite_query` *(Conditional)* | `query`, `retry_count` | Triggered when `needs_rewrite == True` and `retry_count < settings.max_retries`. LLM expands and de-noises the query, then updates `state["query"]`. | Loops back to `retrieve` |
| **5** | `generate` | `context`, `query` | Generates a grounded, hallucination-resistant response based on validated context. | `messages: [AIMessage]` |
| **6** | `output_guard` | Generated answer | Checks output against security rules, redacts sensitive info, and appends security notes. | Returns `ChatResponse` $\rightarrow$ `END` |

---

## 3. Evaluation & Trade-off Analysis of CRAG Strategies

During the design phase of the Corrective RAG pipeline, several strategies for relevance checking and query rewriting were analyzed and compared:

### Strategy 1: LLM-as-a-Grader (Implemented)
- **Mechanism:** Evaluates each retrieved document chunk against the query using a lightweight structured LLM prompt (`GradeDocument(is_relevant, reason)`).
- **Pros:**
  - **High Semantic Accuracy:** Understands nuanced context, complex technical reasoning, and synonyms that embeddings or keyword matches miss.
  - **Explainability:** Returns a structured reason for why each chunk is accepted or rejected.
- **Cons:**
  - **Latency:** Extra LLM call per chunk before generation.
  - **Token Cost:** Incurs token costs for grading chunks.
- **Verdict:** **Selected** for maximum precision in production environments where preventing hallucinations is the top priority.

---

### Strategy 2: Reciprocal Rank Fusion (RRF) Agreement Metric
- **Mechanism:** Leverages `vector_rank` and `bm25_rank` from `HybridRetriever`. If the top 5 chunks from Vector search and BM25 search are completely disjoint (no overlap), it assumes query ambiguity and triggers a rewrite.
- **Pros:**
  - **$0 Cost & 0 ms Extra Latency:** Evaluates rank data computed during retrieval without additional model calls.
- **Cons:**
  - **Heuristic-based:** May falsely trigger rewrites for queries where only one retriever excels (e.g., exact code queries where BM25 dominates, or high-level conceptual questions where Vector dominates).
- **Verdict:** Kept as a fallback/alternative option for high-throughput, low-latency deployment modes.

---

### Strategy 3: Similarity Score Thresholding (Embedding Distance)
- **Mechanism:** Relies solely on cosine similarity or distance cutoffs from `EmbeddingsFilter`. If no document clears the threshold (e.g., `< 0.25`), trigger a rewrite.
- **Pros:**
  - Very fast and computationally cheap.
- **Cons:**
  - **Threshold Brittleness:** Cosine similarity distributions shift across embedding models and document lengths; fixed thresholds often lead to false positives (dropping good chunks) or false negatives (passing noise).
- **Verdict:** Used as a preliminary compression filter in `retrieve`, but backed by the LLM grader in `rerank_documents`.

---

## 4. Query Rewriting Strategies Comparison

| Strategy | Flow | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Iterative Single Rewrite (Implemented)** | LLM generates **1 reformulated query** $\rightarrow$ loops back to `retrieve` $\rightarrow$ bounded by `max_retries`. | • Clean state management in LangGraph.<br>• Minimal latency addition (only 1 extra retrieval cycle).<br>• Controlled token usage. | If the single rewrite is also sub-optimal, requires another retry loop. |
| **Multi-Query Fan-Out** | LLM generates **3–4 perspective queries** in 1 call $\rightarrow$ runs parallel retrieval $\rightarrow$ merges & deduplicates chunks. | • High recall on first rewrite pass.<br>• Covers multiple search intents simultaneously. | • Higher retrieval compute/search load.<br>• Requires complex chunk deduplication and reranking state. |

---

## 5. Summary Configuration

The active pipeline behavior is governed by settings in `app/config.py`:
- `use_llm_grader: bool = True` — Enables LLM-based chunk relevance evaluation.
- `max_retries: int = 3` — Caps the maximum query rewrite attempts.
- `embeddings_filter_threshold: float = 0.25` — Initial similarity cutoff for chunk compression.
- `gemini_llm_model: str = "gemini-3.6-flash"` — Active model powering grading, rewrite, and generation.
