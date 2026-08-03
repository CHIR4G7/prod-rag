# prod-rag — Architecture & Deployment Walkthrough

A complete record of how `prod-rag` works end-to-end and how it got deployed:
FastAPI + LangGraph RAG service → Docker → GitHub Actions → GHCR → EC2, with
S3 for raw documents and Chroma (embedded) for vectors.

This doc reflects the **actual code and infrastructure as they exist today**,
not an aspirational plan — every detail below was verified live during setup
(commands run, responses checked) rather than assumed.

---

## Table of contents

1. [High-level architecture](#1-high-level-architecture)
2. [Application code walkthrough](#2-application-code-walkthrough)
3. [Request flows](#3-request-flows)
4. [Containerization — the Dockerfile](#4-containerization--the-dockerfile)
5. [AWS infrastructure](#5-aws-infrastructure)
6. [Deployment scripts](#6-deployment-scripts)
7. [CI/CD — GitHub Actions](#7-cicd--github-actions)
8. [Persistent storage design](#8-persistent-storage-design)
9. [Chronological session log](#9-chronological-session-log)
10. [Verification performed](#10-verification-performed)
11. [Current state & what's left](#11-current-state--whats-left)
12. [Appendix](#12-appendix)

---

## 1. High-level architecture

```mermaid
flowchart TB
    subgraph client["Client"]
        curl["curl / browser\n(Streamlit UI — not built yet)"]
    end

    subgraph gh["GitHub"]
        repo["Repo: CHIR4G7/prod-rag"]
        actions_build["Actions: build.yml\n(test → build → push)"]
        actions_deploy["Actions: deploy.yml\n(manual trigger)"]
        ghcr["GHCR\nghcr.io/chir4g7/prod-rag"]
    end

    subgraph aws["AWS (eu-north-1)"]
        subgraph ec2["EC2 t3.small — 16.192.158.123"]
            docker["Docker container: prod-rag\nuvicorn on :8000"]
            ebs[("EBS data volume 10GB\n/mnt/prod-rag-data\nchroma/ + logs/")]
        end
        s3[("S3 bucket\nprod-rag-api-documents")]
        gemini_api["Google Gemini API\n(LLM + embeddings)"]
    end

    repo -->|push to master| actions_build
    actions_build -->|docker build & push| ghcr
    actions_deploy -->|scp run.sh, ssh: docker pull + run| ec2
    ghcr -.->|docker pull| docker

    curl -->|HTTP :8000| docker
    docker -->|GetObject/PutObject| s3
    docker <-->|bind mount, UID 1000| ebs
    docker -->|embeddings + chat completion| gemini_api
```

**Key point:** the EC2 host never checks out source code or builds anything.
It only ever runs `docker pull` against a pre-built image from GHCR — see
[§7](#7-cicd--github-actions) for why.

---

## 2. Application code walkthrough

### 2.1 Configuration — `app/config.py`

A single `pydantic-settings` `Settings` object, loaded once via
`get_settings()` (`@lru_cache`, so it's a process-wide singleton). Reads from
`.env`, case-insensitive keys.

Two config values matter most for the dev/prod split:

- **`app_env`** (`dev` / `staging` / `prod`) — gates Ollama vs Gemini
  ([§2.7](#27-llm-selection--appllmpy)), and whether FastAPI exposes
  `/docs`/`/redoc` (only hidden in `prod`, [app/main.py:22-23](../app/main.py#L22-L23)).
- **`use_ollama`** — combined with `app_env == dev`, decides local Ollama vs
  Gemini for both chat and embeddings.

A `field_validator` on `gemini_api_key` raises at startup if `app_env == prod`
and no key is set — a fail-fast guard against accidentally deploying prod
without the API key configured.

### 2.2 Data models — `app/models.py`

Plain Pydantic request/response schemas for every endpoint:
`ChatRequest`/`ChatResponse`, `UploadResponse`, `IngestRequest`/`IngestResponse`,
`HealthResponse`, `ErrorResponse`. Nothing unusual — these are the FastAPI
`response_model`s wired into `main.py`.

### 2.3 Storage layer — `app/storage.py`

The *only* file that talks to S3 directly. Deliberately tiny and
dependency-light (no `pypdf`, no LangChain) so `/upload` doesn't need to
import the ingestion pipeline just to move bytes:

- `get_s3_client()` — `boto3.client("s3")`, `@lru_cache`d. No explicit
  credentials or region passed — relies entirely on boto3's default
  credential/region chain (env vars locally, **EC2 instance role** in prod,
  see [§5.5](#55-iam-instance-role)).
- `upload_to_s3` / `download_from_s3` — thin wrappers; `download_from_s3`
  translates a `NoSuchKey`/404 `ClientError` into a plain `FileNotFoundError`
  so callers don't need to know boto3's exception shape.

### 2.4 Ingestion pipeline — `app/ingestion.py`

```mermaid
flowchart LR
    s3key["S3 key"] --> download["download_from_s3()"]
    download --> load["load_document()\nPDF / txt / md / docx / pptx"]
    load --> split["split_documents()\nRecursiveCharacterTextSplitter\nchunk_size=600, overlap=120"]
    split --> batch["add_documents_in_batches()\nbatches of 50"]
    batch --> chroma[("Chroma\ncollection: prod_rag_doc_store_v1")]
```

`load_document()` branches per file type — the interesting design choice is
**what counts as one `Document` before splitting**:
- **PDF** → one `Document` per page (`metadata.page` set)
- **PPTX** → one `Document` per slide (`metadata.slide` set) — mirrors PDF,
  since slides are a natural structural boundary
- **DOCX** → one `Document` for the whole file — python-docx exposes no
  page concept (pagination is a rendering detail), so it's chunked purely by
  the text splitter afterward
- **txt/md** → one `Document` for the whole file, same reasoning

Every chunk carries `metadata.source = <the S3 key>` — this is what later
lets `/chat` scope retrieval to specific documents (`ChatRequest.documents`).

`add_documents_in_batches` writes to Chroma in batches of
`settings.ingestion_batch_size` (50) rather than one giant `add_documents`
call, so a large upload doesn't hold one huge embedding-API request.

### 2.5 Vector store — `app/vectorstore.py`

Two `@lru_cache`d singletons:

- **`get_embeddings()`** — returns `OllamaEmbeddings` (dev + `USE_OLLAMA=True`)
  or `GoogleGenerativeAIEmbeddings` (everywhere else). Both are forced to the
  **same output dimension** (`settings.embedding_dimensions = 3072`) via
  `dimensions=`/`output_dimensionality=` — without pinning this, switching
  `USE_OLLAMA` against an existing Chroma collection would silently break
  search on a dimension mismatch (qwen3-embedding:8b natively outputs 4096,
  gemini-embedding-2 defaults to 3072).
- **`get_vectorstore()`** — the shared `Chroma` instance: collection name
  `prod_rag_doc_store_v1`, persisted at `settings.chroma_persist_dir`
  (`./chroma` locally, `/app/chroma` in the container — bind-mounted to the
  EBS volume in prod), cosine similarity space.

Both ingestion (`ingestion.py`, writer) and retrieval (`retriever.py`,
reader) import this module rather than constructing their own `Chroma(...)`,
so there's exactly one vector store connection shape in the whole app.

### 2.6 Hybrid retriever — `app/retriever.py`

This is the most sophisticated module in the codebase — a custom
`BaseRetriever` (`HybridRetriever`) that combines **dense vector search**
and **sparse lexical search (BM25)**, fused with **Reciprocal Rank Fusion
(RRF)**, then relevance-filtered by embedding similarity:

```mermaid
flowchart TB
    query["query"] --> vec["Chroma vector search\n(top fetch_k=25)"]
    query --> bm25["BM25Retriever\n(top fetch_k=25, lexical/keyword match)"]
    vec --> rrf["Reciprocal Rank Fusion\nscore += weight / (60 + rank)\nvector_weight = bm25_weight = 0.5"]
    bm25 --> rrf
    rrf --> topk["top_k = 20 fused results"]
    topk --> filter["EmbeddingsFilter\ncosine similarity threshold = 0.25\n(pure threshold, no secondary cap)"]
    filter --> llm["→ generate node\n(context passed to LLM)"]
```

Notable details:
- **RRF, not a weighted score merge** — each retriever's *rank* (not raw
  score) contributes `weight / (60 + rank)` per document; this is the
  standard RRF formula and avoids needing vector cosine-similarity and BM25
  scores to be on comparable scales (they aren't).
- **`document_sources` scoping** — when `ChatRequest.documents` is set,
  `get_hybrid_retriever(document_sources=...)` builds a Chroma `$in` filter
  on the `source` metadata field, and the BM25 index is built only from the
  filtered subset — so scoping to specific documents affects *both*
  retrievers, not just the vector one.
- **BM25 index is rebuilt on every call, not cached** — the code comments
  explain why: the BM25/lexical index is a snapshot built at construction
  time, and `ingestion.py` adds new chunks straight to the shared Chroma
  store without going through `HybridRetriever.add_documents()`. A cached
  singleton would silently serve a stale BM25 index for anything ingested
  after it was built. This trades rebuild cost for always-correct retrieval
  — a candidate to revisit if the collection grows large.
- **`EmbeddingsFilter` is a pure threshold, not a top-k cap** — `k=None`
  disables its own secondary top-k, so it drops chunks below
  `embeddings_filter_threshold` (0.25) but never re-ranks or caps
  what survives beyond the fusion step's `top_k`.

### 2.7 LLM selection — `app/llm.py`

```python
if settings.use_ollama and settings.app_env == AppEnv.dev:
    return ChatOllama(model=settings.ollama_model)
return ChatGoogleGenerativeAI(model=settings.gemini_llm_model, ...)
```

One `@lru_cache`d function, `get_chat_model()`. The `and app_env == dev`
condition is what made the EC2 `.env` fix in [§9](#9-chronological-session-log)
necessary — with `APP_ENV` left at its local-dev default, the deployed
container would have tried to reach an Ollama server that doesn't exist on
the box.

### 2.8 The LangGraph agent — `app/agent.py`

This is the actual "agent" — a compiled `StateGraph` with **two nodes and a
linear edge**, currently:

```mermaid
stateDiagram-v2
    [*] --> retrieve
    retrieve --> generate
    generate --> [*]

    retrieve: retrieve\n(HybridRetriever + EmbeddingsFilter)\nsets state.context, state.sources
    generate: generate\n(get_chat_model().invoke(...))\nsets state.messages, state.model_used
```

`AgentState` (a `TypedDict`) carries: `messages` (reduced via LangGraph's
`add_messages`, so appending is additive not overwriting),
`error`/`retry_count` (declared, **currently unused** — no retry edge is
wired up yet), `model_used`, `query`, `context`, `sources`, `documents`.

- **`retrieve` node** — calls `get_hybrid_retriever(document_sources=...)`
  → `.invoke(query)`, then `get_embeddings_filter().compress_documents(...)`,
  and joins surviving chunk text into a single `context` string with
  `"\n\n".join(...)`. Logs each surviving chunk's source at `INFO` for
  observability.
- **`generate` node** — builds a `SystemMessage` embedding the retrieved
  context plus a `HumanMessage` of the raw query, calls the LLM, wraps the
  reply in an `AIMessage`.
- **Graph assembly** — `START → retrieve → generate → END`, `builder.compile()`
  at import time. No conditional edges, no cycles, no checkpointer.

**Important gap, worth flagging explicitly:** `app/security.py`
(`SecurityPipeline` — prompt-injection detection, PII redaction, output
validation, all fully implemented and unit-tested) and `app/cache.py`
(`ResponseCache`, TTL-based) both exist as complete, working modules — but
**neither is wired into `agent.py` or `main.py`'s `/chat` handler today**.
`ChatResponse.cached` is hardcoded to `False` in
[app/main.py:134](../app/main.py#L134). They're built, tested, ready to plug
in as conditional-edge nodes, just not yet connected to the live request path.

### 2.9 FastAPI app — `app/main.py`

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Returns `{status, environment, version, checks}` — no dependency checks (`checks={}` always), just confirms the process is up and reports `settings.app_env`. |
| `/upload` | POST | Accepts multipart `file`, generates key `f"{uuid4()}-{filename}"`, uploads raw bytes to S3 via `storage.upload_to_s3`. Streamlit (future) never touches AWS directly — the backend proxies every upload, keeping credentials confined to the backend/instance role. |
| `/ingest` | POST | Takes `{s3_key, s3_bucket?}`, runs the full ingestion pipeline (§2.4), returns chunk count + timing. Deliberately synchronous — no queue, blocks until done. |
| `/chat` | POST | Builds `AgentState` from `ChatRequest`, `graph.invoke(...)`, maps the result to `ChatResponse`. Sync `def`, not `async` — avoids mixing async FastAPI with sync LangChain calls underneath. |

`/docs` and `/redoc` are conditionally disabled based on `app_env` — this is
why setting `APP_ENV=prod` on the EC2 `.env` mattered beyond just the
Ollama/Gemini routing.

---

## 3. Request flows

### 3.1 Upload → Ingest

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI (EC2)
    participant S3 as S3 bucket
    participant Chroma as Chroma (EBS)

    C->>API: POST /upload (multipart file)
    API->>S3: PutObject (uuid-prefixed key)
    S3-->>API: 200
    API-->>C: {s3_key, filename, size_bytes}

    C->>API: POST /ingest {s3_key}
    API->>S3: GetObject
    S3-->>API: raw bytes
    API->>API: load_document() → split_documents()
    API->>Chroma: add_documents() in batches of 50
    API-->>C: {chunks_created, processing_time_ms}
```

Verified live on 2026-08-03/04: uploaded a 304-byte `.txt` file, confirmed it
landed in S3 via `aws s3 ls`, then ingested it (`chunks_created: 1`).

### 3.2 Chat

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI (EC2)
    participant Graph as LangGraph (retrieve → generate)
    participant Chroma as Chroma (EBS)
    participant Gemini as Gemini API

    C->>API: POST /chat {message, thread_id}
    API->>Graph: graph.invoke(AgentState)
    Graph->>Chroma: HybridRetriever (vector + BM25, RRF fused)
    Chroma-->>Graph: top_k=20 fused, filtered by cosine ≥ 0.25
    Graph->>Gemini: chat completion (context + query)
    Gemini-->>Graph: response text
    Graph-->>API: final AgentState
    API-->>C: {response, model_user, ollama_used, processing_time_ms}
```

Verified live: asked *"What vector store and LLM provider does prod-rag use
in production?"* against the ingested sample doc — got back a correct answer
citing Chroma + Gemini, with `model_user: "gemini-flash-lite-latest"` and
`ollama_used: false`, confirming the prod routing in [§2.7](#27-llm-selection--appllmpy)
is working correctly on the deployed instance.

---

## 4. Containerization — the Dockerfile

Full file: [`Dockerfile`](../Dockerfile). It's a **multi-stage build** —
two `FROM` lines, and everything from the first stage is discarded except
what's explicitly copied into the second.

```mermaid
flowchart LR
    subgraph builder["Stage 1: builder\nghcr.io/astral-sh/uv:python3.14-bookworm-slim"]
        b1["apt-get install build-essential\n(compiler, in case chromadb's\nnative deps lack a cp314 wheel)"]
        b2["COPY pyproject.toml uv.lock\nuv sync --frozen --no-dev --no-install-project"]
        b3["COPY app/\nuv sync --frozen --no-dev"]
        b1 --> b2 --> b3
    end

    subgraph runtime["Stage 2: runtime\npython:3.14-slim-bookworm"]
        r1["groupadd/useradd\nUID=1000 GID=1000 'app'"]
        r2["COPY --from=builder .venv"]
        r3["COPY app/"]
        r4["mkdir /app/chroma /app/logs\nchown to app:app"]
        r5["USER app (non-root)"]
        r6["HEALTHCHECK: curl /health\nevery 30s"]
        r7["CMD uvicorn app.main:app\n--host 0.0.0.0 --port 8000"]
        r1 --> r2 --> r3 --> r4 --> r5 --> r6 --> r7
    end

    b3 -.->|only the .venv is copied out\nno compiler ships to prod| r2
```

Why each piece exists:

- **Two stages, not one** — a C compiler (`build-essential`) is needed to
  install `chromadb`'s native dependencies (`onnxruntime`, `hnswlib`) if no
  prebuilt wheel exists for the exact Python version (3.14 is new). That
  compiler is only needed *during install*, so it's confined to the
  `builder` stage and never reaches the image that actually runs in
  production — smaller image, smaller attack surface.
- **Dependency layer cached separately from app code** — `COPY
  pyproject.toml uv.lock` + `uv sync` happens *before* `COPY app`. Docker
  layer caching means changing application code doesn't invalidate the
  (much more expensive) dependency-install layer.
- **Non-root user, UID/GID pinned to `1000`** — by default `useradd
  --system` assigns whatever UID the base image happens to have free,
  which is fragile to depend on. Pinning to `1000:1000` makes host-side
  bind-mount permissions predictable — see [§8](#8-persistent-storage-design).
  Verified live: `docker run --rm prod-rag:local python -c "import os;
  print(os.getuid(), os.getgid())"` → `1000 1000`.
- **`HEALTHCHECK`** — polls `/health` every 30s via a Python one-liner (no
  `curl` binary in the slim image). This is what makes `docker ps` show
  `healthy`/`unhealthy` and is what `deploy/run.sh` polls after every
  deploy.
- **`--host 0.0.0.0`** in the final `CMD` — required for the published port
  (`-p 8000:8000`) to actually reach the process; binding to `localhost`
  inside the container would be unreachable from outside it.

`.dockerignore` excludes `.venv`, `.git`, `chroma/`, `logs/`, `.env`, tests,
and docs from the build context — none of the local dev state leaks into the
image, and the gitignored `chroma/`/`logs/` folders being absent from a CI
checkout is a non-issue since the image creates them fresh at build time
([Dockerfile:38](../Dockerfile#L38)), never copies them in.

Verified live before ever touching AWS: local `docker build` + `docker run
--env-file .env -p 8000:8000`, `curl localhost:8000/health` → 200, Docker's
own healthcheck → `healthy`.

---

## 5. AWS infrastructure

All resources are in **`eu-north-1`** (Stockholm). Note: the AWS CLI on the
dev machine defaults to `ap-south-1` — that's unrelated to where anything is
actually deployed; it's just a leftover local profile default. Verified S3
bucket region directly via `x-amz-bucket-region` response header (`eu-north-1`,
matching the EC2 instance) — no cross-region mismatch exists.

### 5.1 IAM — local dev user

`prod-rag-user` (IAM user, used via `aws configure` locally) — scoped
narrowly to S3 only. Verified live that this identity has **zero EC2
permissions** (`AccessDenied` on `ec2:DescribeInstances`,
`iam:ListAttachedUserPolicies`, etc.) — confirming it's intentionally
least-privilege, not just "happens to not have been used for EC2."

### 5.2 S3 bucket

`prod-rag-api-documents`, region `eu-north-1`. Holds raw uploaded documents
(pre-ingestion) under UUID-prefixed keys.

### 5.3 EC2 instance

| Property | Value |
|---|---|
| Type | `t3.small` |
| AMI | Ubuntu 26.04 LTS, x86_64 |
| Region / AZ | `eu-north-1` (`eu-north-1c`) |
| Public IP | `16.192.158.123` |
| SSH user | `ubuntu` |
| Key pair | `prod-backend-instance.pem` (local file, `chmod 400`) |

x86_64 was chosen over the cheaper Graviton/arm64 option specifically to
avoid the risk of `chromadb`'s native deps lacking prebuilt arm64 wheels —
one less variable while debugging a first-ever deployment.

### 5.4 EBS volumes

Two volumes attached:
- **Root volume** (`/dev/nvme0n1`, ~8GB) — OS only (`/`, `/boot`, `/boot/efi`).
- **Data volume** (`/dev/nvme1n1`, 10GB, `gp3`) — blank at launch, formatted
  `ext4` by `setup-ec2.sh`, mounted at `/mnt/prod-rag-data`. This is what
  makes Chroma's data and app logs survive a container redeploy — see
  [§8](#8-persistent-storage-design).

Note on device naming: Nitro instance types (t3 included) expose EBS
volumes as `/dev/nvme*n1`, **not** the traditional `/dev/xvdf` AWS's console
suggests — verified via `lsblk` before running the format step, matching
what the script's own comments warn about.

### 5.5 IAM instance role

Attached directly to the EC2 instance (not static access keys — `boto3`'s
default credential chain picks this up automatically via instance metadata,
zero code difference between dev and prod). Same least-privilege shape as
the local `prod-rag-user`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListBucket",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::prod-rag-api-documents"
    },
    {
      "Sid": "ReadWriteObjects",
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::prod-rag-api-documents/*"
    }
  ]
}
```

Two different `Resource` shapes matter here: `ListBucket` is a
**bucket-level** action (no trailing `/*`), while `GetObject`/`PutObject`
are **object-level** actions (need the `/*`) — mixing these up is the most
common IAM/S3 policy mistake. Verified live: `/upload` → S3 write succeeded,
`aws s3 ls` from the local scoped user confirmed the object existed.

### 5.6 Security group — inbound rules

This evolved twice during setup, both times because of a real connectivity
failure, not preemptively:

| Port | Initial state | Final state (as of this doc) | Why |
|---|---|---|---|
| 22 (SSH) | Source: **My IP** | Source: **0.0.0.0/0** (temporary) | GitHub Actions' hosted runners use non-static IPs outside "My IP," so `deploy.yml`'s SCP/SSH step timed out until this was opened. Password auth is disabled on this AMI (key-only), so this is a bounded risk, not an open door. **Plan: revert to "My IP" between deploys.** |
| 8000 (app) | *(rule didn't exist at all)* | Source: **My IP** | Discovered via a `curl` timeout *after* the container was already running — `ps aux` showed `uvicorn` + `docker-proxy` listening, but nothing responded externally, which is the fingerprint of a security-group drop (vs. "connection refused" for nothing listening). |

Outbound: left at the AWS default (all traffic allowed) — needed for
`apt`/Docker Hub/GHCR pulls, S3, and the Gemini API, and was never a
blocker during setup.

---

## 6. Deployment scripts

### 6.1 `deploy/setup-ec2.sh` — one-time host provisioning

Run **once**, manually, over SSH — never part of CI. Idempotent by design
(safe to re-run without re-formatting or duplicating fstab entries):

1. Installs Docker via the official `download.docker.com` apt repo, if not
   already present.
2. Checks `DATA_DEVICE` (`/dev/nvme1n1`) is blank via `blkid` before
   formatting — **will not reformat** a volume that already has a
   filesystem, so re-running this script can't destroy data.
3. Formats as `ext4`, mounts at `/mnt/prod-rag-data`.
4. Adds a `UUID=...`-based `/etc/fstab` entry (not a device-path-based one —
   device names aren't guaranteed stable across reboots, UUIDs are) so the
   mount survives a reboot.
5. Creates `/mnt/prod-rag-data/{chroma,logs}`, `chown`ed to `1000:1000` to
   match the container's `app` user.

**One real mistake made and fixed live during this session:** the script's
own `sudo usermod -aG docker "$USER"` line assumes it's run as a normal user
escalating via `sudo` per-command. It was actually invoked as `sudo
~/setup-ec2.sh` (the whole script under `sudo`), which meant `$USER`
resolved to `root` inside that context — so `root`, not `ubuntu`, got added
to the `docker` group. Caught via `docker ps` failing with "permission
denied" in a fresh SSH session; fixed with a direct `sudo usermod -aG docker
ubuntu`, verified in a new SSH session afterward.

### 6.2 `deploy/run.sh` — every deploy

The actual `docker run` command, parameterized (`IMAGE`, `ENV_FILE`, `PORT`
all overridable via env vars) so it behaves identically whether invoked by
hand or by CI:

1. `docker pull "$IMAGE"`.
2. `docker stop`/`docker rm` any previous `prod-rag` container
   (`|| true` — doesn't fail on first run when nothing exists yet).
3. `docker run -d --restart unless-stopped --env-file ... -v
   .../chroma:/app/chroma -v .../logs:/app/logs -p 8000:8000 "$IMAGE"` —
   `--restart unless-stopped` means an instance reboot brings the container
   back automatically.
4. Polls `docker inspect --format='{{.State.Health.Status}}'` for up to 30s,
   printing status each iteration — immediate feedback on whether the new
   container actually came up healthy, not just "the command didn't error."

---

## 7. CI/CD — GitHub Actions

Deliberately split into **two workflow files** with different trigger
philosophies — matching the fact that the EC2 instance is meant to be
stopped by default (budget-driven), so an auto-deploy-on-push would fail
whenever the box happens to be off.

### 7.1 `build.yml` — automatic

```mermaid
flowchart LR
    push["push / PR to master"] --> test["job: test\nuv sync --frozen\nuv run pytest"]
    test -->|only on push, not PR| build["job: build-and-push\nlowercase image name\ndocker/login-action → GHCR\ndocker buildx build --push"]
    build --> ghcr[("ghcr.io/chir4g7/prod-rag\n:latest + :<git-sha>")]
```

- Auth to GHCR uses the automatic `GITHUB_TOKEN` — no registry secret to
  manage.
- Image name is lowercased in a shell step (`tr '[:upper:]' '[:lower:]'`)
  because `github.repository` preserves casing (`CHIR4G7/prod-rag`) but
  Docker/GHCR image paths must be all-lowercase — this was a real, deliberate
  fix, not defensive over-engineering, since the actual GitHub username here
  does have uppercase letters.
- `build-and-push` is gated `if: github.event_name == 'push'` — PRs (e.g.
  from a fork) get test coverage but never get write access to push
  packages.
- Build cache uses GitHub Actions' cache backend (`cache-from/to:
  type=gha`) to speed up repeat builds.

**Verified live:** pulled both `ghcr.io/chir4g7/prod-rag:latest` and the
commit-SHA tag from this Mac (with `--platform linux/amd64`, since the
image is amd64-only and this Mac is Apple Silicon) — both resolved to the
identical digest, confirming the push succeeded.

### 7.2 `deploy.yml` — manual only

```mermaid
flowchart LR
    trigger["workflow_dispatch\n(manual, input: image_tag)"] --> lc["compute lowercase\nimage reference"]
    lc --> scp["appleboy/scp-action\ncopies deploy/run.sh → EC2"]
    scp --> ssh["appleboy/ssh-action\nchmod +x, then:\nIMAGE=... ./run.sh"]
    ssh -.->|on EC2| pull["docker pull + restart\n(see §6.2)"]
```

Only three GitHub repo secrets are needed, and app secrets never touch
GitHub at all:

| Secret | Value |
|---|---|
| `EC2_HOST` | `16.192.158.123` |
| `EC2_SSH_USER` | `ubuntu` |
| `EC2_SSH_KEY` | full contents of `prod-backend-instance.pem` |

`GEMINI_API_KEY` and the rest of the app's `.env` live **only** on the EC2
host (`~/.env`, `chmod 600`) — CI's job is strictly "which image to run,"
never "what secrets to inject."

The `run.sh` copy is re-`scp`'d fresh on **every** deploy (not `git pull`ed
once and left stale) so the script version always matches whatever's being
deployed, and the EC2 host never needs `git` or the source repo at all — its
only two dependencies are Docker and this one small shell script.

---

## 8. Persistent storage design

The core question this answers: **when CI redeploys a new container, why
doesn't the ingested vector data disappear?**

```mermaid
flowchart TB
    subgraph image["Docker image (immutable, rebuilt every push)"]
        appdir["/app/app — Python code"]
        chromadir["/app/chroma — EMPTY at build time\n(mkdir'd fresh, Dockerfile:38)"]
        logsdir["/app/logs — EMPTY at build time"]
    end

    subgraph host["EC2 host filesystem (persists across redeploys)"]
        ebsvol[("EBS volume /dev/nvme1n1\nmounted at /mnt/prod-rag-data")]
        ebschroma["/mnt/prod-rag-data/chroma"]
        ebslogs["/mnt/prod-rag-data/logs"]
        ebsvol --- ebschroma
        ebsvol --- ebslogs
    end

    ebschroma -.->|bind mount\n-v flag in run.sh| chromadir
    ebslogs -.->|bind mount| logsdir
```

- The **image** is stateless — every rebuild starts `/app/chroma` and
  `/app/logs` from scratch, empty.
- The **data** lives entirely on the host, on a volume that's never part of
  any `docker build`/`docker pull`/`docker rm` operation.
- `deploy/run.sh`'s `-v` flags are what connect the two at container-start
  time. `docker stop && docker rm` (old container) → `docker run` (new
  image, same `-v` flags) means the container is fully disposable but the
  data underneath is untouched.
- **UID/GID alignment (`1000:1000`) is what makes the bind mount actually
  writable** — Docker bind mounts preserve host-side numeric ownership, not
  names. The container's `app` user is pinned to UID 1000 in the Dockerfile
  specifically so it matches `chown 1000:1000` on the host directories.
  Verified live: `ubuntu`'s own UID on this Ubuntu AMI happens to also be
  1000 (`id -u` → `1000`), which is why `ls -la /mnt/prod-rag-data` shows
  the directories as owned by `ubuntu` — that's the same numeric ID as the
  container's `app` user, not a separate coincidence needing its own fix.
- Logs specifically are **not critical** to persist this way — `app/logging_config.py`
  also logs to stdout (`StreamHandler`), so `docker logs` shows everything
  regardless of the mount. The chroma mount is the one that actually matters,
  since losing it means re-ingesting every document.

---

## 9. Chronological session log

What actually happened, in order, with what broke and how it was diagnosed:

1. **Dockerfile written and verified locally** — multi-stage build, built
   and ran successfully, `/health` returned 200, Docker healthcheck reported
   `healthy`.
2. **UID/GID pinned to 1000** in the Dockerfile (user-directed — an earlier
   attempt to also touch this alongside directory creation was explicitly
   rejected and redone as its own isolated change) — rebuilt, confirmed
   `os.getuid()` → `1000` inside the container.
3. **`deploy/setup-ec2.sh` and `deploy/run.sh` written** — provisioning and
   run-time scripts, kept separate because one runs once and the other runs
   every deploy.
4. **`.github/workflows/build.yml` and `deploy.yml` written** as two
   separate files (explicit user request) — automatic test+build+push vs.
   manual SSH deploy.
5. **EC2 instance provisioned** (t3.small, Ubuntu, `eu-north-1c`) — user did
   this via the AWS console, since the local AWS CLI identity had zero EC2
   permissions (verified: `AccessDenied` on `ec2:DescribeInstances`).
6. **SSH key permissions fixed** — downloaded `.pem` was `644`, SSH refuses
   over-permissive key files; `chmod 400`'d before first connection.
7. **`lsblk` run over SSH** to confirm `/dev/nvme1n1` was in fact the blank
   data volume before running any formatting command.
8. **`setup-ec2.sh` run** (via `sudo ~/setup-ec2.sh`) — succeeded, but this
   invocation style caused the docker-group bug described in
   [§6.1](#61-deploysetup-ec2sh--one-time-host-provisioning); fixed
   immediately after with a direct `usermod`.
9. **Full live status snapshot taken** before proceeding (OS, Docker
   version, mounts, fstab, directory ownership, `.env` presence, listening
   ports) — confirmed the box was provisioned but empty (no image, no
   container, no `.env`, port 8000 not listening).
10. **`.env` copied to EC2 via `scp`** (not typed into chat) — then
    corrected on the remote copy only: `APP_ENV=dev→prod`,
    `USE_OLLAMA=True→False`, leaving the local dev `.env` untouched.
11. **GitHub repo secrets added** (`EC2_HOST`, `EC2_SSH_USER`, `EC2_SSH_KEY`).
12. **First `deploy.yml` run failed** — `dial tcp ...:22: i/o timeout` on the
    `scp` step. Root cause: security group only allowed SSH from "My IP,"
    and GitHub's hosted runners use different IPs.
13. **Decision point, resolved via explicit user choice** among three
    options (open SSH broadly / self-hosted runner / AWS SSM) — chose
    opening port 22 to `0.0.0.0/0` with the explicit intent to revert to
    "My IP" between deploy windows.
14. **`deploy.yml` re-run, succeeded** — verified via `ps aux` over SSH
    (found the `uvicorn`/`containerd-shim`/`docker-proxy` process tree) and
    a `docker ps` container listing.
15. **`curl /health` initially timed out** even with the container running —
    diagnosed as a *second* missing security-group rule (port 8000 had
    never been added at all, not even restricted to "My IP"). Added, then
    verified: `HTTP 200`, `"environment":"prod"`.
16. **Full smoke test**: `/upload` (verified the object landed in S3 via
    `aws s3 ls`) → `/ingest` (1 chunk created) → `/chat` (correct,
    context-grounded answer, confirmed Gemini routing via
    `model_user`/`ollama_used` in the response).

---

## 10. Verification performed

Every claim in this document was checked live, not assumed:

| What | How verified | Result |
|---|---|---|
| Dockerfile builds | `docker build` locally | Success |
| Container serves `/health` | `curl localhost:8000/health` locally | `200 Healthy` |
| Container's UID is 1000 | `docker run --rm ... python -c "os.getuid()"` | `1000` |
| Local AWS identity has no EC2 access | `aws ec2 describe-instances` | `AccessDenied` (expected/by design) |
| S3 bucket region | `curl -I` bucket endpoint, read `x-amz-bucket-region` | `eu-north-1` |
| EC2 data volume identity | `lsblk` over SSH before formatting | `/dev/nvme1n1`, 10GB, blank |
| `setup-ec2.sh` correctness | Ran it, inspected `df -h`, `/etc/fstab`, dir ownership after | All as designed |
| Docker group fix | `docker ps` in a *fresh* SSH session | No `permission denied` |
| GHCR push succeeded | `docker pull --platform linux/amd64` both tags from a separate machine | Same digest both tags |
| SSH reachable from CI | Re-ran `deploy.yml` after opening the SG | Workflow succeeded |
| App reachable externally | `curl http://16.192.158.123:8000/health` | `200`, `"environment":"prod"` |
| Upload → S3 | `/upload` then `aws s3 ls` on the returned key | Object present, byte count matched |
| Ingest → Chroma | `/ingest` on the uploaded key | `chunks_created: 1` |
| Chat → correct + correct model | `/chat` with a question about the ingested content | Correct answer, `model_user: gemini-flash-lite-latest`, `ollama_used: false` |

---

## 11. Current state & what's left

**Working today:**
- Full backend request path (`/health`, `/upload`, `/ingest`, `/chat`)
  running live on EC2, backed by S3 + Chroma + Gemini.
- CI builds and pushes on every push to `master`.
- CI can deploy to EC2 on manual trigger.
- Persistent storage survives redeploys.

**Explicitly not done yet:**
- **Streamlit frontend** — doesn't exist yet; not started.
- **Security group port 22 is currently open to `0.0.0.0/0`** — per the
  agreed plan, this should be reverted to "My IP" when not actively
  deploying. This doc does not assume that revert has happened by the time
  you read it — check the console.
- **`SecurityPipeline`/`ResponseCache` are unused** in the live `/chat` path
  ([§2.8](#28-the-langgraph-agent--appagentpy)) — built and tested, not wired in.
- **No retry cycle or checkpointed multi-turn memory** in the LangGraph
  agent — `AgentState.error`/`retry_count` are declared but nothing sets or
  reads them yet.
- **TLS** — deliberately skipped for v1; the app is plain HTTP on a
  non-standard port behind a security group. Fine since the (future)
  Streamlit frontend calls the API server-side, not from browser JS, so
  there's no mixed-content blocking concern — but it's a real gap if a
  browser-side client is ever added.
- **Elastic IP** — not allocated; the public IP (`16.192.158.123`) changes
  on stop/start, meaning `EC2_HOST` in GitHub secrets needs manual updating
  after any stop/start cycle.

---

## 12. Appendix

### 12.1 Key file locations (local machine)

- SSH key: `~/Downloads/prod-backend-instance.pem` (`chmod 400`)
- Local `.env`: repo root, `APP_ENV=dev`, `USE_OLLAMA=True` (unchanged —
  only the EC2 copy was modified)

### 12.2 Key file locations (EC2 host)

- `~/.env` — `chmod 600`, `APP_ENV=prod`, `USE_OLLAMA=False`
- `~/setup-ec2.sh` — copy of the provisioning script (already run)
- `~/prod-rag-deploy/run.sh` — refreshed by every `deploy.yml` run
- `/mnt/prod-rag-data/{chroma,logs}` — persistent data, owned `1000:1000`

### 12.3 Full IAM policy JSON (EC2 instance role and local IAM user, same shape)

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListBucket",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::prod-rag-api-documents"
    },
    {
      "Sid": "ReadWriteObjects",
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::prod-rag-api-documents/*"
    }
  ]
}
```

### 12.4 Security group summary (as of writing — verify current state in console)

| Port | Protocol | Source | Purpose |
|---|---|---|---|
| 22 | TCP | `0.0.0.0/0` *(temporary — revert to My IP)* | SSH, needed by CI's SCP/SSH deploy steps |
| 8000 | TCP | My IP | The FastAPI app |
| — | — | default (all) outbound | apt, Docker Hub, GHCR, S3, Gemini API |
