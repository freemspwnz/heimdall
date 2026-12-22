# Heimdall

[![CI](https://github.com/freemspwnz/heimdall/actions/workflows/ci.yml/badge.svg)](https://github.com/freemspwnz/heimdall/actions/workflows/ci.yml)

Open-source DevOps agent for a homelab.

You ask a question in the CLI. Heimdall classifies it, loads matching runbooks from disk, optionally runs their `heimdall-calls` checklists, then may query Loki, VictoriaMetrics, and Docker. Status and meta questions get a short report without a restart proposal. If a restart still looks like the fix, it prints the exact command and waits for latin `y` / `yes`. It never restarts anything on its own.

Local agent on the same host as the stack (`serve` + thin CLI). No SSH, no Telegram, no unrestricted shell. Knowledge is your inventory and runbooks — not upstream wikis. Vector search is only a fallback when no runbook file was loaded.

## Stack

- Python 3.12+, asyncio, FastAPI, LangGraph, uv
- GigaChat-3-Ultra via `langchain-gigachat`; local `sentence-transformers` embeddings (`intfloat/multilingual-e5-base` by default) or llama.cpp `/v1/embeddings`, plus local cross-encoder rerank (`BAAI/bge-reranker-v2-m3` by default)
- pgvector in a dedicated `heimdall` database
- Celery + Redis for async knowledge ingest
- aiohttp clients for Loki and VictoriaMetrics
- Docker Engine API via the local Unix socket (`DOCKER_HOST=unix://…` only)

## Setup (host)

```bash
uv sync --group dev --group embeddings
cp .env.example .env
# fill GIGACHAT_CREDENTIALS, POSTGRES_DSN, REDIS_URL (and URLs if needed)
```

Torch is pinned to the CPU wheel (no CUDA). `EMBEDDER_TYPE=local` (default) uses `EMBEDDER_MODEL`; the first run downloads the embedding model from Hugging Face (~1 GB). Set `EMBEDDER_TYPE=gigachat` and `EMBEDDER_MODEL=Embeddings` only if your GigaChat plan includes embeddings. Set `EMBEDDER_TYPE=llamacpp` and `EMBEDDER_URL` to embed against an external llama.cpp `/v1/embeddings` server.

`EMBEDDER_PREFIXES=e5` (default) prepends `query: ` / `passage: ` for E5-like models. Set `EMBEDDER_PREFIXES=none` for models that expect raw text. Changing prefixes requires re-ingest. Consider re-ingesting after switching the embeddings model.

On startup the store probes the embedder and creates the `heimdall` table with that vector size. The default `intfloat/multilingual-e5-base` model is 768-dimensional. If the existing `embedding` column has a different size, startup fails until the table is dropped.

Fallback vector search fetches 20 candidates, reranks them with `CROSS_ENCODER_TYPE=local` (`CROSS_ENCODER_MODEL`, default `BAAI/bge-reranker-v2-m3`), and keeps 5. The first local rerank run also downloads that model. Set `CROSS_ENCODER_TYPE=llamacpp` and `CROSS_ENCODER_URL` to score against an external llama.cpp `/v1/rerank` server.

Create a dedicated database and enable pgvector (as a Postgres superuser):

```sql
CREATE DATABASE heimdall;
\c heimdall
CREATE EXTENSION vector;
```

If you previously indexed with another embedder, prefix policy, or embedding dimension, drop the old table and re-ingest so stored vectors match the current settings. After a drop, the next startup recreates the table with the current embedder's vector size.

```sql
DROP TABLE IF EXISTS heimdall;
```

On startup the store creates the `heimdall` table when missing and keeps an existing table of the same vector size, so a normal restart with the same embedder does not require a drop.

Start the runtime and a Celery worker (ingest needs Redis + worker), then open the client REPL:

```bash
uv run python -m heimdall serve
# other terminal — same .env / REDIS_URL:
uv run celery -A heimdall.infrastructure.celery.app worker -l INFO -Q celery -c 1
# other terminal:
uv run cli
# at the heimdall> prompt:
ingest
```

`ingest` queues a background task and prints the chunk count when it finishes.

## Knowledge and `heimdall-calls`

Set `KNOWLEDGE_DIR` (Compose default: `./docs/knowledge` → `/app/docs/knowledge`). Layout:

- `inventory.md` — service passport for ingest / context
- `runbooks/*.md` — one file per topic; `classify` picks names from this catalog

Selected runbooks are read whole from disk into the graph. Embeddings search and cross-encoder rerank run only if no file loaded.

Optional closed fences in a runbook are executed once per question in `preflight`, before investigate, outside the model's tool budget. Closed fences are stripped from the text the model sees; unclosed fences are left in place and recorded as errors.

````markdown
```heimdall-calls
docker_inspect container=postgres
loki_query container=postgres since=30m
vm_query query=pg_up
```
````

One tool name per line; `key=value` args (quotes keep spaces). Read tools take `container=` (`docker_inspect`, `docker_logs`, `loki_query`); Loki builds LogQL from the container name (`filter=` / `since=` optional). `vm_query` uses MetricsQL `query=` and/or scrape `job=`. Fence is optional — not every runbook needs one. Demo content lives under `docs/knowledge`.

`ingest` still indexes the tree for the search fallback. After changing runbook **files** for file-by-source / fences, a restart is enough for disk reads; re-`ingest` only if you care about the vector index.

## Docker / Compose (guest)

Run Heimdall as containers on your homelab Docker network instead of installing Python on the host. Compose starts `heimdall` (serve) and `heimdall-worker` (Celery). Redis must be reachable at `REDIS_URL` (bring your own, or uncomment the example service in `compose.yml`).

**Prepare before first run:**

```bash
cp .env.example .env
mkdir -p data/hf && touch data/heimdall-checkpoints.sqlite
```

Edit `.env` for Compose: Loki, VictoriaMetrics, Postgres, and Redis URLs must use **Docker DNS names** on the monitoring network (e.g. `http://loki:3100`, `postgresql://…@postgres:5432/heimdall`, `redis://…@redis:6379/0`). `127.0.0.1` works only for host `uv run`, not inside the container. See commented examples in `.env.example`.

The compose file joins an **external** network (`HEIMDALL_NETWORK`, default `monitoring`).

**Checkpoints:** `./data/heimdall-checkpoints.sqlite` is bind-mounted for LangGraph HITL resume. Create the empty file with `touch` before the first run — otherwise Docker may create a directory at that path. Checkpoints stay in a local SQLite file on purpose (not Postgres/Redis), so resume is not tied to a service the agent might restart.

**Docker socket:** Compose mounts `/var/run/docker.sock`. Treat this like root-level control over the Docker daemon; use only on trusted hosts.

**Image target:** `HEIMDALL_IMAGE_TARGET=embeddings` (default) includes local `sentence-transformers` for the local embedder and local cross-encoder. Set `slim` only with `EMBEDDER_TYPE=gigachat` or `EMBEDDER_TYPE=llamacpp`, and `CROSS_ENCODER_TYPE=llamacpp`; the slim image has no local models.

**Build proxy:** Compose passes `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` into the `uv sync` build stages. Set them in the shell or project `.env` when the build host cannot reach PyPI directly.

**HF cache:** `./data/hf` → `/data/hf` (`HF_HOME`). The `data/` tree is gitignored.

```bash
docker compose up -d
docker compose exec -it heimdall cli
# at the heimdall> prompt:
ingest
```

**Pull from GHCR** (images publish on `v*` tags):

```bash
docker pull ghcr.io/freemspwnz/heimdall:v0.6.1-embeddings
docker pull ghcr.io/freemspwnz/heimdall:v0.6.1-slim
docker pull ghcr.io/freemspwnz/heimdall:embeddings
docker pull ghcr.io/freemspwnz/heimdall:latest   # slim only
```

Tag format: `vX.Y.Z-slim` / `vX.Y.Z-embeddings`, plus floating `:slim`, `:embeddings`, and `:latest` (slim).

### Example questions

```text
Что с postgres?
Как дела у redis?
Как в целом дела на хосте?
Почему не открывается сервис за Traefik?
Почему отвалился туннель?
```

### HITL

If Heimdall proposes a restart, it prints `docker restart <name>` with reason and risk, then waits. Type `y` or `yes` to apply; anything else skips. Never restarted: `postgres`, `redis`, `traefik`, `3x-ui`, `adguardhome`. A proposal also requires this turn's `docker inspect` to show that container as down.

## Tests

Unit tests and offline agent evals use fakes — no live GigaChat, Loki, Docker, or Postgres in default pytest. PR / `main` run lint, mypy, and pytest; images build on version tags.

```bash
make check
```

## Commands

| Command | Purpose |
| --- | --- |
| `uv run python -m heimdall serve` | Long-running agent runtime |
| `uv run celery -A heimdall.infrastructure.celery.app worker -l INFO -Q celery -c 1` | Ingest worker (needs Redis) |
| `uv run cli` | Client REPL on the host |
| `docker compose up -d` | Start serve + worker |
| `docker compose exec -it heimdall cli` | Client REPL inside the container |
| `ingest` | Queue knowledge ingest (REPL; waits for chunk count) |
| `make check` | Local lint, format check, mypy, pytest |
