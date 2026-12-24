import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import cached_property
from pathlib import Path
from typing import Self

from langchain_core.embeddings import Embeddings

from heimdall.application.protocols import (
    Graph,
    Logger,
    Scheduler,
    VectorStore,
)
from heimdall.application.use_cases import Decide, Ingest, Investigate, Resume

from .agent import build_graph
from .agent.embedders import build_embeddings
from .agent.splitters import MarkdownSplitter
from .agent.stores import open_pgvectorstore
from .aiohttp import AiohttpClient, build_tcp_session, build_unix_session
from .celery.scheduler import CeleryScheduler
from .settings import Settings


class Container:
    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings,
        store: VectorStore,
        graph: Graph,
        logger: Logger,
    ) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._store = store
        self._graph = graph
        self._logger = logger

    @classmethod
    @asynccontextmanager
    async def open(cls, settings: Settings, logger: Logger) -> AsyncIterator[Self]:
        async with AsyncExitStack() as stack:
            tcp_session = await stack.enter_async_context(build_tcp_session())
            unix_session = await stack.enter_async_context(
                build_unix_session(settings.docker_socket_path)
            )
            semaphore = asyncio.Semaphore(1)
            http = AiohttpClient(tcp_session, logger)
            unix = AiohttpClient(unix_session, logger)
            embeddings = build_embeddings(settings, semaphore, http, logger)
            store = await stack.enter_async_context(
                open_pgvectorstore(settings.postgres_dsn, embeddings, logger)
            )
            graph = await stack.enter_async_context(
                build_graph(settings, store, embeddings, semaphore, http, unix, logger)
            )
            yield cls(settings, embeddings, store, graph, logger)

    @property
    def logger(self) -> Logger:
        return self._logger

    @cached_property
    def ingest_uc(self) -> Ingest:
        return Ingest(
            Path(self._settings.knowledge_dir),
            self._store,
            MarkdownSplitter(self._logger),
            self._logger,
        )

    @cached_property
    def decide_uc(self) -> Decide:
        return Decide(self._graph)

    @cached_property
    def investigate_uc(self) -> Investigate:
        return Investigate(self._graph)

    @cached_property
    def resume_uc(self) -> Resume:
        return Resume(self._graph)

    @cached_property
    def scheduler(self) -> Scheduler:
        return CeleryScheduler()
