# S3 Ingestion + LangGraph RAG Agent + AWS Deployment

## Context

`prod-rag` is a FastAPI + LangChain project that currently has only scaffolding: a `/health` endpoint, `Settings`/`ChatRequest`/`ChatResponse` models, a tested `ResponseCache`, and a tested `SecurityPipeline` (input sanitization, PII redaction, output validation). `app/agent.py` has an empty `AgentState` TypedDict skeleton importing `StateGraph` but no nodes or graph. The user has never used LangGraph before and wants to learn it by building this project's two missing features: (1) uploading a document, chunking it, embedding it, and storing it in a vector DB, and (2) a retrieval + LLM-answering agent. They also want to deploy this to AWS on a fixed budget of $100 credit over 184 days (~$16.30/month ceiling).

Decisions already made with the user:
- **Vector store: Chroma, embedded mode** (in-process, persisted to local disk / an EBS path in prod — no separate server).
- **LLM/embeddings in prod: Gemini-only**, via `langchain-google-genai`. Ollama stays dev-only (already gated by `settings.use_ollama` / `settings.app_env`).
- **Document upload: S3-based** — files land in S3 first, then get ingested.
- Confirmed no vector store / document loader / AWS SDK dependency exists anywhere in the repo yet, and confirmed by import check that `boto3`, `pypdf`, `langchain-chroma`, `chromadb`, `langchain-text-splitters` are genuinely missing from the venv (not transitively pulled in by `langchain`). `langgraph.checkpoint.memory` (`MemorySaver`) is already available — no new dependency needed for multi-turn memory.

The plan below is staged so each milestone is small, buildable, and testable on its own before the next one adds a new LangGraph concept — going from a 2-node linear graph, to conditional edges (reusing the already-built `SecurityPipeline`/`ResponseCache`), to a retry cycle, to optional checkpointed memory.

---

## Phase 1 — Dependencies, config, one-time AWS setup

**Files:** `pyproject.toml`, `app/config.py`

- `uv add boto3 pypdf langchain-chroma langchain-text-splitters` (`langchain-chroma` pulls `chromadb` transitively).
- Extend `Settings` with defaults so the app still boots with no new env vars: `chroma_persist_dir: str = "./chroma_db"`, `chroma_collection_name: str = "prod_rag_docs"`, `chunk_size: int = 1000`, `chunk_overlap: int = 150`, `retrieval_top_k: int = 4`, `s3_bucket_name: str | None = None`. No new `aws_region` field — let boto3's standard credential/region chain handle that (env var locally, instance metadata on EC2).
- One-time manual AWS setup: create an S3 bucket, and an IAM user scoped to `s3:ListBucket` (on the bucket) plus `s3:GetObject`/`s3:PutObject` (on objects in it), configured locally via `aws configure`. `PutObject` is needed because FastAPI proxies uploads from the Streamlit frontend to S3 (see Phase 2) — the backend is the only thing that ever touches AWS credentials, Streamlit never gets its own. This is the same permission shape that becomes an EC2 instance role in Phase 8.

**Verify:** `uv sync`; `python -c "from app.config import get_settings; print(get_settings())"`; a local `boto3.client("s3").list_objects_v2(Bucket=...)` call succeeds.

---

## Phase 2 (Feature A) — Ingestion: S3 → chunk → embed → Chroma

Kept **synchronous** for v1 — the API call blocks until ingestion finishes and returns a chunk count. No queue/worker; full S3-event→SQS pipeline is a deferred v2 idea, not built now.

Upload flow: the Streamlit app never talks to AWS directly. It sends the raw file to FastAPI, which uploads to S3 itself (proxied) — this keeps AWS credentials confined to the backend (local IAM user in dev, EC2 instance role in prod, see Phase 8) and out of the Streamlit app entirely. This means the IAM policy on that backend identity needs `s3:PutObject` in addition to `s3:GetObject`/`s3:ListBucket`.

**New files:**
- `app/storage.py` — pure S3 I/O, no RAG/document concepts: `get_s3_client()` (`boto3.client("s3")`, relies on the default credential chain — `~/.aws/credentials` locally, instance role in prod, no explicit keys passed), `upload_to_s3(bucket, key, content: bytes) -> None`, `download_from_s3(bucket, key) -> bytes` (raises a clear not-found error on a 404/`NoSuchKey` response). Kept separate from `ingestion.py` so `POST /upload` only needs to import this thin module — not `pypdf`, the text splitter, or the embeddings client.
- `app/vectorstore.py` — `get_embeddings()` (`GoogleGenerativeAIEmbeddings` off `settings.gemini_embedding_model`) and `get_vectorstore()` (`@lru_cache`d `Chroma(...)` using `settings.chroma_persist_dir`/`chroma_collection_name`). Shared by both ingestion (writer) and the agent (reader), so it's its own module rather than living inside `ingestion.py`.
- `app/ingestion.py` — document-processing pipeline only, imports `download_from_s3` from `storage.py` when it needs bytes:
  - `load_document(content, filename) -> list[Document]` — `.pdf` via `pypdf.PdfReader` directly (one `Document` per page; skip `langchain_community`'s loader to avoid its heavier dependency chain), `.txt`/`.md` as plain UTF-8 text, anything else raises "unsupported file type".
  - `split_documents(docs, chunk_size, chunk_overlap)` — `RecursiveCharacterTextSplitter` from `langchain_text_splitters`.
  - `ingest_s3_object(bucket, key) -> dict` — orchestrates `download_from_s3` → load → split → `get_vectorstore().add_documents(...)`, returns `{"chunks_created": ..., "source": key}`.

**Modified files:**
- `app/models.py` — add `UploadResponse` (`s3_key`, `filename`, `size_bytes`), `IngestRequest` (`s3_key: str`, `s3_bucket: str | None`), `IngestResponse` (`s3_key`, `chunks_created`, `status`, `processing_time_ms`). Reuse existing `ErrorResponse` for failures.
- `app/main.py`:
  - `POST /upload` — accepts a multipart file (`UploadFile`) from Streamlit, generates a key (e.g. `f"{uuid4()}-{file.filename}"` to avoid collisions), calls `storage.upload_to_s3`, returns `UploadResponse`. Streamlit calls this first, then calls `/ingest` with the returned `s3_key` — kept as two separate calls/endpoints (rather than one combined upload+ingest call) so ingestion stays independently retriable/re-runnable without re-uploading.
  - `POST /ingest` — resolves bucket (`request.s3_bucket or settings.s3_bucket_name`, 400 if neither set), calls `ingestion.ingest_s3_object`, times it, maps `FileNotFoundError`→404 and other errors→400/500 via `ErrorResponse`.

**Verify:** a manual script `test_ingestion.py` (same style as the existing root `test.py`) that ingests a sample `.txt`/`.pdf` from the bucket and runs `get_vectorstore().similarity_search(...)` to confirm retrieval finds it. Plus `tests/test_ingestion.py` (real pytest) for `load_document`/`split_documents` against in-memory fixtures, and `tests/test_storage.py` for `upload_to_s3`/`download_from_s3` against a mocked S3 client (`moto` or `unittest.mock`) — none of these need real network/credentials, staying fast like the existing `tests/test_security*.py`.

---

## Phase 3 (Feature B, M1) — Minimal graph: retrieve → generate

**Modified file:** `app/agent.py`. Extend `AgentState` with `query: str`, `context: Optional[str]`, `sources: Optional[list[str]]` (kept as an explicit string field rather than re-deriving from `messages`, since every later node needs a plain string).

**New file:** `app/llm.py` — `get_chat_model()`: returns `ChatOllama(...)` if `settings.use_ollama and settings.app_env == AppEnv.dev`, else `ChatGoogleGenerativeAI(model=settings.gemini_llm_model, ...)`. Kept separate so it's independently testable and `agent.py` stays focused on graph wiring.

Nodes: `retrieve` (Chroma retriever with `search_kwargs={"k": settings.retrieval_top_k}`, sets `context`/`sources`), `generate` (builds `SystemMessage`+`HumanMessage`, calls `get_chat_model()`, appends `AIMessage` via the existing `add_messages` reducer, sets `model_used`). Graph: `START → retrieve → generate → END`, compiled once at module level.

**Verify:** manual script `test_agent_v1.py` — hardcoded `query`, `graph.invoke(...)`, print `context`/`model_used`/final message. Requires Phase 2's sample doc already ingested.

---

## Phase 4 (Feature B, M2) — Guardrails + cache as conditional edges

This is where LangGraph's `add_conditional_edges` gets introduced, using code that's already built and tested — no new security/cache logic, just routing.

**Modified file:** `app/agent.py`. Extend `AgentState`: `security_notes: list[str]`, `cached: bool`, `final_response: Optional[str]`. Module-level singletons: `security_pipeline = SecurityPipeline()`, `response_cache = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)` (single-process/in-memory — fine for the one-instance, one-worker deployment target in Phase 8).

Nodes: `input_guard` (runs `security_pipeline.check_input`, sets `error` on rejection), `cache_check` (runs `response_cache.get`, sets `cached`/`final_response` on hit), `output_guard` (runs `security_pipeline.check_output` on success, or a fallback message if `error` is set), `cache_store` (stores unless it was an error or already a cache hit — this "don't store" logic lives inside the node, not as a separate conditional edge).

Routing functions (the actual new concept): `route_after_input_guard → "continue"|"blocked"`, `route_after_cache_check → "hit"|"miss"`. Rewired edges: `START→input_guard→{continue:cache_check, blocked:END}`, `cache_check→{miss:retrieve, hit:END}`, `retrieve→generate→output_guard→cache_store→END`.

**Verify:** manual script `test_agent_v2.py` — same query invoked twice (confirm `cached=True` and faster on the 2nd call), and an injection-style query (reuse phrasing from `tests/test_security.py`) confirming it short-circuits before `retrieve` ever runs.

---

## Phase 5 (Feature B, M3) — Retry as a cycle

Teaches the concept that makes LangGraph more than a linear chain: a graph edge can loop back on itself.

**Modified file:** `app/agent.py`. `generate` catches exceptions from the LLM call: on failure returns `{"error": str(e), "retry_count": state["retry_count"]+1}`; on success clears `error` and sets `messages`/`model_used`. New routing function `route_after_generate → "retry" if error and retry_count <= settings.max_retries else "proceed"`. Edge: `generate→{retry:generate, proceed:output_guard}`.

Key point to internalize: **state mutation happens in nodes, never in routing functions** — `retry_count` is incremented inside `generate`, and `route_after_generate` only reads state and returns a string key. This is the standard LangGraph pattern.

**Verify:** manual script `test_agent_v3.py` — fake chat model that raises for the first N calls then succeeds; confirm `retry_count` in final state and that the loop actually terminates once it exceeds `settings.max_retries` (test with `max_retries` set low for speed).

---

## Phase 6 (Feature B, M4 — optional stretch) — Multi-turn memory via `thread_id`

`ChatRequest.thread_id` and the pre-existing `add_messages` reducer strongly imply this was intended; cheap to add since `langgraph.checkpoint.memory` is already installed.

**Modified file:** `app/agent.py` — `checkpointer = MemorySaver()`, compile with `builder.compile(checkpointer=checkpointer)`, invoke with `config={"configurable": {"thread_id": state["thread_id"]}}` (add `thread_id: str` to `AgentState`). Note explicitly: `MemorySaver` is in-memory — history resets on app restart; fine for this project's single-process scope, `SqliteSaver`/`PostgresSaver` is the named-but-not-designed upgrade path.

**Verify:** manual script `test_agent_v4.py` — two invokes on the same `thread_id` where the second references "it" from the first turn; a third invoke on a different `thread_id` confirms no leakage.

---

## Phase 7 — Wire the graph into `POST /chat`

**Modified file:** `app/main.py`. `POST /chat` (sync `def`, not async — avoids stacking async-FastAPI + async-LangChain onto everything else; `.ainvoke()` is a named later upgrade) builds the initial `AgentState` from `ChatRequest`, calls `graph.invoke(...)`, times it, maps final state to `ChatResponse` (`response=final_state["final_response"]`, `cached=final_state["cached"]`, `model_user=final_state["model_used"]`, etc.).

Error handling: hard input rejection → `HTTPException(400, ErrorResponse(...))` (genuinely a bad request). Soft redaction/blocked-output/retries-exhausted → still `200 OK`, `ChatResponse.response` carries the safe fallback text (the exchange completed, it was just sanitized).

**Verify:** `uvicorn app.main:app --reload`; `POST /chat` via `/docs` with a question about the ingested doc, confirm sensible answer + `cached=False`; repeat identical request, confirm `cached=True` and lower latency; send an injection-style message, confirm 400.

---

## Phase 8 (Feature C) — AWS deployment on the $100 / 184-day budget

**Why not Lambda:** Chroma embedded mode writes to a persistent local directory; Lambda's `/tmp` is ephemeral per-invocation, which would force re-embedding on every cold start. Needs a persistent-disk compute target: **EC2**.

**Instance:** `t3.small` (x86_64), Ubuntu 24.04 LTS — recommended over the ~20%-cheaper `t4g.small` (Graviton) for this *first* deployment specifically to avoid the risk of `chromadb`'s native deps (onnxruntime, hnswlib) lacking prebuilt arm64 wheels, which would add debugging surface on top of a first-ever LangGraph project and first-ever AWS deployment happening simultaneously. Note `t4g.small` as a v2 cost optimization once x86_64 is proven working.

**Budget reality check** (illustrative us-east-1 on-demand pricing):

| Scenario | EC2 compute | EBS (8–10GB gp3) | S3 | Total over 184 days |
|---|---|---|---|---|
| Running 24/7 | ~$91 | ~$4.80 | <$0.20 | **~$96 — nearly the entire budget** |
| **Stopped by default, ~2–3 hrs/day for demos** (recommended) | ~$10–11 | ~$4.80 | <$0.20 | **~$15–16 — leaves ~85% margin** |

EBS keeps billing while the instance is stopped (the volume persists) — that's fine and expected, keep it small. **Do not** allocate a static Elastic IP if stopping/starting repeatedly (an unattached EIP is billed ~$3.60/mo); just re-fetch the current public IP before each demo. If the AWS account is under 12 months old, free-tier `t2/t3.micro` + 30GB EBS could make the stopped-by-default scenario essentially free — worth checking, but the plan doesn't depend on it.

**Secrets/access:** `GEMINI_API_KEY` via a `chmod 600` `.env` on the instance (consistent with the existing `SecretStr`/`.env` convention) — Parameter Store is a named-but-deferred hardening step. S3 access via an **IAM instance role** (not static keys), scoped to `ListBucket`/`GetObject`/`PutObject` on the one bucket — same shape as the Phase 1 local IAM user (write access needed since the deployed FastAPI still proxies Streamlit uploads to S3, see Phase 2), so `boto3`'s default credential chain picks it up automatically with **zero code changes** between dev and prod. Lock the security group to a specific known IP for SSH/app port, not `0.0.0.0/0` — on a fixed-budget personal account, an exposed port is a real risk of the entire credit being burned by cost-abuse.

**Containerization:** a single `Dockerfile`, run via plain `docker run` with the Chroma persist dir bind-mounted onto the EBS volume — not docker-compose, since there's exactly one process (Chroma runs in-process, not as a separate service). Docker's value here is dev/prod reproducibility (especially given `chromadb`'s compiled deps), not orchestration.

**TLS:** skip for v1 — run `uvicorn` on a non-standard port behind the locked-down security group. No domain exists yet and Let's Encrypt needs DNS, not a bare IP. Caddy (two-line `Caddyfile`, automatic TLS) is the named next step once a domain is in the picture.

**Explicitly against Terraform/CDK/ECS/ALB here:** an ALB alone runs ~$16–23/month just for existing — that can consume the entire monthly budget ceiling by itself. ECS's value is horizontally scaling replaceable containers; Chroma embedded is one stateful process on one disk, so there's nothing to scale and ECS+ALB would add operational surface with no payoff. This plan already stacks LangGraph fundamentals + first-ever AWS deployment (IAM, security groups, EC2, EBS) — adding IaC state management or container orchestration on top would spend the remaining learning budget on DevOps plumbing instead of the actual goal. A manual/scripted single-instance setup is also trivial to inspect and tear down by hand, which matters for someone new to AWS.

**Verify:** from the EC2 instance — `docker build`, `docker run` with the instance role attached and EBS-mounted persist dir, hit `/health` → `/ingest` → `/chat` from a local machine against the public IP, confirm a Chroma-backed answer; stop the instance, restart it later, confirm the ingested data is still there.

---

## Critical files
- `app/agent.py` — the LangGraph graph itself (state, nodes, conditional edges, cycle). Core of Feature B.
- `app/storage.py` — S3 upload/download, used by the `/upload` endpoint and by `ingestion.py`.
- `app/ingestion.py` — load/split/embed orchestration (Feature A).
- `app/vectorstore.py` — shared Chroma singleton, used by both ingestion and the agent.
- `app/config.py` — extended `Settings` (Chroma path/collection, chunk size/overlap, top-k, S3 bucket) everything else reads from.
- `app/main.py` — `/upload`, `/ingest`, and `/chat` endpoints wired to existing `ChatRequest`/`ChatResponse`/`ErrorResponse`.
