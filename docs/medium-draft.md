# From Localhost to EC2: Building and Shipping a Production RAG Pipeline

*A draft — fill in your own voice, screenshots, and the bits only you remember.*

---

## The idea

I wanted to build something more than a "RAG demo that runs in a notebook." The
goal was `prod-rag`: a FastAPI service that ingests documents into a vector
store and answers questions about them through a LangGraph agent — but built
and shipped the way a real service would be, not a script I run once and
forget. Containerized. CI/CD'd. Actually deployed, on actual cloud infra, with
an actual public IP someone else could hit.

This is the story of getting it from `uvicorn app.main:app --reload` on my
laptop to a live container on an EC2 instance, and everything that broke
along the way — because honestly, the breakages taught me more than the parts
that worked first try.

## The stack

- **FastAPI** for the API surface — `/upload`, `/ingest`, `/chat`
- **LangGraph** for the actual agent — a small state graph, `retrieve → generate`
- **Chroma**, embedded (no separate server) — the vector store, persisted to disk
- **A hybrid retriever I'm genuinely proud of** — dense vector search *and*
  BM25 keyword search, fused with Reciprocal Rank Fusion, then filtered by
  embedding similarity before anything reaches the LLM
- **Google Gemini** for chat and embeddings in production; Ollama locally for
  free, fast iteration
- **S3** for raw document storage, **Docker** to package it, **GitHub Actions**
  to build and ship it, **EC2** to run it

*[Maybe drop an architecture diagram here — I have a Mermaid one in
`docs/architecture-and-deployment.md` if you want to lift it.]*

## Deciding what "production" actually meant on a $0 budget

No ALB. No ECS. No Terraform. Every one of those has real value — until you
remember an Application Load Balancer alone can cost more per month than the
entire budget for this project. So the deployment target became: one EC2
instance, one Docker container, one EBS volume for anything that needs to
survive a redeploy. Boring, cheap, and — crucially — something I could
actually *understand* end to end, since this was my first time touching
LangGraph and my first real AWS deployment in the same project.

## Containerizing it: the multi-stage build lesson

The first real design decision was the Dockerfile. `chromadb` ships native
dependencies (`onnxruntime`, `hnswlib`), and Python 3.14 is new enough that I
couldn't be sure every wheel existed prebuilt for it. So the build needed a
C compiler — but I didn't want that compiler anywhere near the image that
actually runs in production.

The fix is a pattern I'd read about but never needed until now: a **two-stage
build**. One stage installs everything, compiler included. The second stage
starts completely fresh and copies over *only* the finished virtual
environment. The compiler never makes it to the image that ships.

```dockerfile
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim AS builder
# ... install deps, compiler included ...

FROM python:3.14-slim-bookworm
COPY --from=builder --chown=app:app /app/.venv ./.venv
# no compiler here at all
```

I also pinned the container's user to a fixed UID (`1000`) instead of letting
Docker pick one — a decision that seemed like paranoia at the time and turned
out to matter a lot, more on that below.

## The part nobody warns you about: persistent data vs. disposable containers

Here's the question that actually shaped the whole deployment design: *when
CI redeploys a new container, why wouldn't all my ingested vector data just
disappear?*

The answer is that the Docker image has to be treated as completely
disposable — rebuilt from scratch on every push, `chroma/` and `logs/`
starting empty every time — while the actual data lives somewhere the image
build process never touches: a second EBS volume, mounted directly into the
container at run time.

```
docker run \
  -v /mnt/prod-rag-data/chroma:/app/chroma \
  -v /mnt/prod-rag-data/logs:/app/logs \
  ...
```

New container, same data. That UID pinning from earlier turned out to be the
missing piece that made this actually work — Docker bind mounts preserve
*numeric* ownership, not usernames, so the container's user and the host
directory's owner had to be the exact same number for writes to succeed.

## Splitting CI/CD into "safe to automate" and "needs a human"

I split the GitHub Actions setup into two workflows on purpose:

- **`build.yml`** — runs on every push. Tests, then builds and pushes a
  Docker image to GHCR. Fully automatic, zero risk.
- **`deploy.yml`** — manual only (`workflow_dispatch`). SSHes into EC2, pulls
  the new image, restarts the container.

Why not chain them? Because the whole point of running this on a fixed
budget was stopping the EC2 instance when I'm not using it. An automatic
deploy that fires on every push would just fail every time the instance
happened to be off. Better to keep the expensive, stateful part of the
pipeline a deliberate button-press.

## Where it actually broke (the fun part)

Nothing about this shipped clean on the first try, and I think that's the
more useful part of this story than the "and then it worked" part.

**The security group rejected my own CI.** First `deploy.yml` run failed
with `dial tcp ...:22: i/o timeout`. Took a minute to realize why: I'd locked
SSH down to "my IP" for security — which is exactly right for *me*
connecting, and exactly wrong for GitHub's hosted runners, which don't run
from my IP at all. Fair trade-off decision to make consciously (open SSH
broadly, rely on key-only auth) rather than by accident.

**A `sudo` habit bit me.** My one-time EC2 setup script has a line that adds
the current user to the `docker` group. I ran the *whole script* under
`sudo` instead of letting it escalate line-by-line — which meant `root` got
added to the `docker` group instead of my actual login user. `docker ps`
came back "permission denied" in my very next SSH session. Fixed with one
direct `usermod` command, but it's the kind of bug that's obvious in
hindsight and invisible while you're typing the command.

**The API "ran" but answered nobody.** Container up, healthcheck green,
`ps aux` showing `uvicorn` listening on 8000 — and `curl` just timed out.
Turned out the port 8000 security group rule had never actually been
created at all, only the SSH one. A silently-dropped packet times out; a
genuinely closed port refuses the connection immediately. That distinction
is what pointed me at the security group instead of the app.

## The payoff

```
$ curl http://<ec2-ip>:8000/health
{"status":"Healthy","environment":"prod","version":"1.0","checks":{}}
```

And then, the real test — upload a document, ingest it, ask a question about
it, on the actual deployed instance:

```
$ curl -X POST http://<ec2-ip>:8000/chat -d '{
  "message": "What vector store and LLM provider does prod-rag use in production?",
  "thread_id": "smoke-test-1"
}'

"prod-rag uses: Vector Store: Chroma, LLM Provider: Google Gemini models"
```

Correct answer, grounded in the document I'd just uploaded seconds earlier,
running on a $16-a-month EC2 box on the other side of the world from me.
That's the moment this stopped being a pile of config files and started
being a real, running system.

## What I'd tell past-me

- Multi-stage Docker builds aren't an optimization you bolt on later — decide
  on them before you write the first `RUN` line.
- Pin your container's UID explicitly. "Whatever Docker picks" is a landmine
  for anything touching a bind mount.
- A timeout and a refused connection are different bugs wearing the same
  disguise. Learn to tell them apart before you start debugging the wrong
  layer.
- Split your CI into "safe to run on every push" and "needs a human to
  press the button" — don't let convenience quietly reintroduce risk you
  already decided to avoid.

## What's next

- A Streamlit frontend, hosted separately, hitting this API
- Wiring the (already-built, already-tested) prompt-injection/PII pipeline
  into the live `/chat` path — right now it exists but isn't actually in the
  request flow yet
- A retry cycle in the LangGraph agent for when the LLM call fails
- Eventually, TLS and a real domain instead of a bare IP

*[Your closing thoughts here — what surprised you most, what you'd do
differently, who this might be useful for.]*
