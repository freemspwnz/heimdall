import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import cached_property
from pathlib import Path
from typing import Self

from langchain_core.embeddings import Embeddings

# from langchain_core.vectorstores import VectorStore
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from heimdall.application.protocols import (
    Graph,
    Logger,
    Scheduler,
)
from heimdall.application.use_cases import Decide, Ingest, Investigate

from .agent import GraphDeps, LangGraphRunner, build_graph
from .agent.embedders import build_embedder
from .agent.llms import build_gigachat
from .agent.splitters import MarkdownSplitter
from .agent.stores import LCPGVectorStore, open_pgvectorstore
from .agent.tools import Docker, Loki, VictoriaMetrics
from .aiohttp import AiohttpClient, build_tcp_session, build_unix_session
from .celery.scheduler import CeleryScheduler
from .settings import Settings


class Container:
    def __init__(
        self,
        settings: Settings,
        http: AiohttpClient,
        unix: AiohttpClient,
        checkpointer: AsyncSqliteSaver,
        embedder: Embeddings,
        store: LCPGVectorStore,
        semaphore: asyncio.Semaphore,
        logger: Logger,
    ) -> None:
        self._settings = settings
        self._http = http
        self._unix = unix
        self._checkpointer = checkpointer
        self._embedder = embedder
        self._store = store
        self._semaphore = semaphore
        self._logger = logger

    @classmethod
    @asynccontextmanager
    async def open(cls, settings: Settings, logger: Logger) -> AsyncIterator[Self]:
        async with AsyncExitStack() as stack:
            tcp_session = await stack.enter_async_context(build_tcp_session())
            unix_session = await stack.enter_async_context(
                build_unix_session(settings.docker_socket_path)
            )
            checkpointer = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(settings.checkpoint_path)
            )
            semaphore = asyncio.Semaphore(1)
            embedder = build_embedder(settings, semaphore, logger)
            store = await stack.enter_async_context(
                open_pgvectorstore(settings.postgres_dsn, embedder, logger)
            )
            http = AiohttpClient(tcp_session, logger)
            unix = AiohttpClient(unix_session, logger)
            yield cls(
                settings, http, unix, checkpointer, embedder, store, semaphore, logger
            )

    @property
    def store(self) -> LCPGVectorStore:
        return self._store

    @property
    def embedder(self) -> Embeddings:
        return self._embedder

    @property
    def logger(self) -> Logger:
        return self._logger

    @cached_property
    def graph(self) -> Graph:
        deps = GraphDeps(
            store=self.store,
            embedder=self.embedder,
            chat=build_gigachat(self._settings, self._semaphore, self._logger),
            docker=Docker(self._settings.docker_host, self._unix, self._logger),
            loki=Loki(self._settings.loki_url, self._http, self._logger),
            vm=VictoriaMetrics(
                self._settings.victoriametrics_url, self._http, self._logger
            ),
            logger=self._logger,
        )
        raw = build_graph(deps=deps, checkpointer=self._checkpointer)
        return LangGraphRunner(raw, self._logger)

    @cached_property
    def ingest_uc(self) -> Ingest:
        return Ingest(
            Path(self._settings.knowledge_dir),
            self.store,
            MarkdownSplitter(self._logger),
            self._logger,
        )

    @cached_property
    def decide_uc(self) -> Decide:
        return Decide(self.graph)

    @cached_property
    def investigate_uc(self) -> Investigate:
        return Investigate(self.graph)

    @cached_property
    def scheduler(self) -> Scheduler:
        return CeleryScheduler()
