# Changelog

## [Unreleased]

### Added

- GitHub Actions run Docker smoke and GitHub Release steps from `scripts/ci/` instead of inline workflow bash
- Makefile `help` and `clean` run from `scripts/make/help.sh` and `scripts/make/clean.sh`

## [0.8.0]

### Breaking

- uv dependency group `embeddings` renamed to `transformers` (use `uv sync --group transformers`)
- Docker image build target and tags `embeddings` renamed to `full` (`HEIMDALL_IMAGE_TARGET=full`, `ghcr.io/...:full`)
- Embedder env vars renamed: `EMBEDDER` → `EMBEDDER_TYPE`, `LOCAL_EMBEDDER_MODEL` → `EMBEDDER_MODEL`; `GIGACHAT_EMBEDDER_MODEL` is gone (`EMBEDDER_TYPE=gigachat` uses `EMBEDDER_MODEL=Embeddings`)
- Runbook `heimdall-calls` fences no longer run; put the same tool lines under `## Checks`
- HITL resume moved to `POST /v1/resume/{run_id}` (was `/v1/runs/{run_id}/resume`) and answers with an SSE stream of the rest of the run instead of `204`
- `POST /v1/ask` closes the stream at `hitl`; `report` for that run comes from the resume response
- Celery is gone: ingest, ask, and resume run on a Redis-backed Taskiq worker (`uv run taskiq worker heimdall.infrastructure.taskiq.worker:build_worker --workers 1 --max-async-tasks 10`). Compose `heimdall-worker` uses the `taskiq` entrypoint. `serve` only enqueues jobs, so Redis and the worker are required for ask as well as ingest
- Compose mounts the Docker socket, checkpoints, knowledge, and HF cache on `heimdall-worker` only; `serve` no longer loads models or talks to GigaChat/Postgres
- pgvector table `heimdall` is created from the probed embedding length; startup fails when an existing `embedding` column has a different size (drop the table and re-ingest)

### Added

- PGVector hybrid search (vector plus full-text) configured on store startup
- HNSW index on stored embeddings via langchain-postgres hybrid search setup
- Cross-encoder reranking after vector retrieval (`CROSS_ENCODER_TYPE` local or llamacpp)
- llama.cpp OpenAI-compatible HTTP client for embeddings (`/v1/embeddings`, `EMBEDDER_TYPE=llamacpp`, `EMBEDDER_URL`)
- llama.cpp Jina-compat HTTP client for cross-encoders (`/v1/rerank`, `CROSS_ENCODER_URL`)
- Configurable embedder prefixes (`EMBEDDER_PREFIXES=e5` or `none`); changing prefixes requires re-ingest
- RAG retrieval evals (`make evals-rag`) with hit@k, MRR, and search latency; agent contract evals moved under `evals/model`
- Taskiq queue for ingest, ask, and resume, with SSE relay from the worker event feed
- Structured serve, worker, and graph logging (retrieve `sources=`, preflight planned tools, classify `question_kind`, ask/run and ingest lifecycle, tool outcomes)

### Changed

- Runtime knowledge comes from the vector store: `classify`, `retrieve`, and `## Checks` no longer read runbook files. Disk is only the `ingest` input, so edited files need a re-ingest
- The classify catalog lists a runbook by name and H1, and includes `## Когда` when that section exists; a missing `Когда` leaves the section empty
- `## Checks` runs only when every loaded chunk belongs to a selected runbook; the splitter keeps the section in one chunk
- `preflight` reads runbook `## Checks` sections instead of `heimdall-calls` fences
- Ingest splits markdown on `#`, `##`, and `###`; chunk metadata keeps `h1`/`h2`/`h3`, and a new `#` heading closes the previous section
- HITL continues from the LangGraph checkpoint instead of a waiting coroutine; leaving the confirm prompt no longer sends a decline
- Fallback retrieve fetches 20 hybrid candidates, reranks them with the cross-encoder, and keeps 5; retrieve policy sits on `RerankRetriever` instead of the store
- Cross-encoder or embedder failures during fallback search yield an empty document list
- GigaChat chat and embeddings share one asyncio semaphore; concurrent asks are allowed while a run waits on HITL (`busy` is no longer emitted)
- Agent graph is assembled asynchronously without `GraphDeps`
- Vector store wrappers renamed from `LCInMemoryVectorStore` / `LCPGVectorStore` to `InMemoryVectorStore` / `PGVectorStore`
- Settings split into CLI, serve, and worker; `serve` only needs Redis and the listen address
- `langsmith` dropped from direct dependencies

### Fixed

- Preflight warnings for a bad line or unknown tool include the runbook `source`
- llama.cpp embed and rerank fail immediately when the sync bridge is called from the same event loop instead of deadlocking on `future.result()`
- llama.cpp embed timeouts are wrapped as `HttpError`, and the embed timeout is 60s

## [0.7.0]

### Added

- `Splitter` protocol and `MarkdownSplitter` (`langchain-text-splitters`: header split on `##`/`###` plus recursive 800/100) wired into ingest via container and Celery
- Graph context packed as per-node views (`graph/context/sections.py` + named views) instead of a shared profile switch

### Changed

- Retrieve stores hits as LangChain `Document`s; knowledge context and preflight fences read `page_content` / `metadata` from documents
- Retrieve goes through `VectorStore.as_retriever` instead of calling similarity search on the store directly
- Knowledge ingest no longer uses the domain markdown chunker / `Chunk` model

### Fixed

- Retriever `Document` ids are preserved (tests assert content/metadata rather than dropping ids)
- Markdown headers stay in chunk `page_content` (`strip_headers=False`) so inventory/runbook headings remain in embeddings and prompts

## [0.6.1]

### Fixed

- Compose / Dockerfile forward `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` into `uv sync` stages so image builds work behind a proxy
- Opening the pgvector store no longer fails when the `heimdall` table already exists

## [0.6.0]

### Breaking

- Graph tools no longer use the domain `Observation` list: read tools return structured `ToolResult` artifacts on LangChain `ToolMessage`s, and node context is built from message history (`ToolNode` for tool execution)
- Custom vector store implementations are gone; ingest / retrieve / Celery use logged LangChain InMemory and PGVector wrappers only
- `heimdall-calls` fence args match tool schemas: `docker_inspect` / `docker_logs` / `loki_query` take `container=` (optional `filter=` / `since=` / `tail=`). Raw LogQL in `loki_query query=…` and `name=` are invalid

### Added

- Logged LangChain store wrappers (`LCInMemoryVectorStore`, `LCPGVectorStore`) wired through ingest, retrieve, and the Celery ingest path
- `ModelLogHandler` for native `langchain-gigachat` request/response logging
- Demo `gitea` runbook and inventory entry (restartable) under `docs/knowledge`
- Investigate serializes parallel preflight `tool_calls` into single-call AI/Tool turns so GigaChat history stays valid

### Changed

- Chat uses native GigaChat via `langchain-gigachat` builders instead of a custom chat wrapper path
- Pytest suite layout mirrors package layers (`tests/test_app|test_dom|test_infra|test_pres|test_evals`); collection uses `--import-mode=importlib`

### Fixed

- Demo and README `heimdall-calls` examples use the current tool argument names
- Preflight demo-knowledge tests assert required fence args, not only tool names

## [0.5.1]

### Fixed

- Compose `heimdall-worker` overrides the image `ENTRYPOINT` so Celery starts instead of `serve`
- HTTP client logs use uppercase Loguru level names (`WARNING` / `DEBUG`)

## [0.5.0]

### Breaking

- `POST /v1/ingest` is asynchronous: returns `202` with `{"task_id": ...}` instead of `{"count": N}`. Poll `GET /v1/ingest/{task_id}` (or use the CLI, which waits and prints the chunk count)
- Removed the custom GigaChat HTTP client and `GIGACHAT_OAUTH_URL`. Chat/embeddings use `langchain-gigachat`; configure `GIGACHAT_EMBEDDER_MODEL` when needed
- Dropped application models `ToolCall` / `ChatMessage` / `ChatResult` / `ToolSpec` and the `Embedder` protocol in favor of LangChain types

### Added

- Knowledge ingest on a Redis-backed Celery worker, `Scheduler` port / `TaskResult`, compose `heimdall-worker`, and `REDIS_URL` in `.env.example` (Redis secrets scrubbed in logs)
- LangSmith tracing for GigaChat and tool calls (`LANGSMITH_*` via dotenv on serve)
- Structured LLM output for classify, diagnose, propose, and answer (`with_structured_output` / pydantic field specs)
- Per-node LLM context profiles, colocated prompts/examples, and dynamic few-shot banks tuned to real runbook names
- Offline and live agent contract evals (`evals/`), tag/reason metrics and JSON under `evals/results`, Makefile targets; offline suite in default pytest CI
- FastAPI request logging via `BackgroundTasks` (including after SSE for ask)
- `HttpClient` / `HttpResponse` protocols with an `AiohttpClient` adapter (logged requests, `HttpError`)
- Explicit composition root `Container` (replaces `infrastructure/deps.py`)

### Changed

- Chat and embeddings go through langchain-gigachat / LangChain `Embeddings`
- Graph tools use LangChain `@tool` and native `ToolCall` dicts
- Use cases are callable classes injected via FastAPI `Depends`; routes no longer take infra ports from `app.state`
- Agent code lives under `infrastructure/agent` (graph, tools, llms, embedders, stores)
- Docker / Loki / VictoriaMetrics clients moved under `agent/tools`; CLI HTTP client under `presentation/cli`
- Dropped application-layer tool protocols; tools depend on `HttpClient`
- Prompt context assembly extracted into `nodes/context` with an explicit `PROFILES` table
- Verify LLM context is limited to last pre-action inspect plus post inspect/logs

### Fixed

- `.env` loads with `override=True` so stale shell variables do not stick over file values
- Celery app no longer constructs full `Settings` at import time (CI-safe without secrets)
- REPL treats transport failures as `HttpError` after the aiohttp adapter wrap

## [0.4.0]

### Breaking

- Removed the `heimdall` console script. Start the runtime with `python -m heimdall serve` (including the image `ENTRYPOINT`). The REPL is the separate `cli` script (`uv run cli`, `docker compose exec -it heimdall cli`)
- A restart confirm accepts only latin `y` / `yes`

### Added

- Compose healthcheck: the service is healthy once `HEIMDALL_URL/health` answers
- Makefile targets for local lint, typecheck, and tests
- Server logging for model requests/responses, tool observations, and the context the model saw
- `classify` picks `question_kind` (`meta` / `status` / `diagnose` / `action`) and runbook file names in one call
- Report-only path: `meta` / `status` finish in `answer` without propose or HITL
- `investigation_notes` keep investigate's final prose for diagnose, propose, and answer
- File-by-source retrieve: selected runbooks load whole from disk; vector search is fallback only
- `preflight` runs closed `heimdall-calls` fences from disk-loaded runbooks before investigate (outside the per-round tool budget)
- Demo `heimdall-calls` examples plus `host` / `redis` runbooks under `docs/knowledge`
- Vector store can list indexed chunks in ingest order

### Fixed

- Ingest refuses a missing or empty knowledge directory and keeps the existing chunks
- REPL `ingest` prints the chunk count, and a refusal prints the server detail instead of `ClientResponseError: 400`
- GigaChat access token is reused only while more than five minutes remain, and a request is retried once after 401
- `sentence-transformers` is imported only when the local embedder loads, so CI and the slim image do not need that group
- Restart only when this turn's `docker inspect` shows the target down (exited / dead / restarting / unhealthy); never restart `postgres`, `redis`, `traefik`, `3x-ui`, or `adguardhome`
- Observations record the tool name plus target / query / window so later nodes can match facts to a container
- Docker inspect observations keep container state instead of the full inspect blob
- Loki log lines keep the container label
- Compose joins the monitoring network; listen address and client URL follow the environment
- Report prompt asks for status on informational questions
- Dropped hard-coded tunnel disclaimer and prompt rules; limits live in runbooks
- REPL Cyrillic editing: `readline` plus UTF-8 locale in the image (no `PYTHONIOENCODING`)
- Skip a second investigate round when notes exist but no new observations arrived
- Skip undecodable runbook files when building the classify catalog

### Changed

- Split the package into application, domain, infrastructure, and presentation layers. Agent behavior is unchanged
- Serve and the CLI are separate processes. The CLI talks to the API over HTTP, and a HITL decision is a bool until the graph resumes
- Dropped the unused `CliChannel` after thin-client HITL
- A disconnected SSE ask declines the pending HITL run through `decide`
- Tunnel inventory and the restart allowlist cover 3x-ui only; sing-box is no longer part of this host's docs
- mypy typechecks langgraph imports (`py.typed` is shipped by the package)
- Graph path is `retrieve → preflight → investigate`; a diagnose retry re-enters investigate without preflight

## [0.3.0]

### Breaking

- Replaced one-shot `heimdall ask` with a long-running `heimdall serve` runtime and a thin CLI client (`heimdall` / `heimdall cli`) that connects over HTTP/SSE

### Added

- `heimdall serve` FastAPI control API (SSE ask stream + HITL resume)
- Compose service runs `heimdall serve` in the background; use `docker compose exec -it heimdall cli` for the client REPL
- Console script `cli` → same entry as `heimdall` (for `docker compose exec -it heimdall cli`)

### Fixed

- CLI HITL confirm uses `Выполнить? [y/N]:` without a second `heimdall>` prompt
- Thin client reads `HEIMDALL_URL` without requiring GigaChat/Postgres credentials

### Changed

- Compose mounts Hugging Face cache as `./data/hf` bind instead of a named volume

## [0.2.0]

### Added

- Docker multi-target images (`slim`, `embeddings`) and `compose.yml` guest setup
- GitHub Actions CI with GHCR publish on `v*` tags

## [0.1.0]

- Initial Heimdall v1 CLI agent (LangGraph, GigaChat, RAG, Loki/VM/Docker tools)
