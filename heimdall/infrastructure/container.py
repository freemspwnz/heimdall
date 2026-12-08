from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import cached_property
from pathlib import Path
from typing import Self

from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from heimdall.application.protocols import (
    Graph,
    Logger,
    Scheduler,
    VectorStore,
)
from heimdall.application.use_cases import Decide, Ingest, Investigate

from .agent import GraphDeps, LangGraphRunner, build_graph
from .agent.embedders import (
    LocalEmbedder,
    build_giga_embedder,
    load_sentence_transformer,
)
from .agent.llms import build_giga_chat
from .agent.stores import PgVectorStore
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
        logger: Logger,
    ) -> None:
        self._settings = settings
        self._http = http
        self._unix = unix
        self._checkpointer = checkpointer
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
            http = AiohttpClient(tcp_session, logger)
            unix = AiohttpClient(unix_session, logger)
            yield cls(settings, http, unix, checkpointer, logger)

    @cached_property
    def store(self) -> VectorStore:
        return PgVectorStore(self._settings.postgres_dsn)

    @cached_property
    def embedder(self) -> Embeddings:
        if self._settings.embedder == "gigachat":
            return build_giga_embedder(self._settings, self._logger)
        return LocalEmbedder(
            model=load_sentence_transformer(self._settings.local_embedder_model),
            logger=self._logger,
        )

    @property
    def logger(self) -> Logger:
        return self._logger

    @cached_property
    def knowledge_dir(self) -> Path:
        return Path(self._settings.knowledge_dir)

    @cached_property
    def graph(self) -> Graph:
        deps = GraphDeps(
            retriever=self.store,
            embedder=self.embedder,
            chat=build_giga_chat(self._settings, self.logger),
            docker=Docker(self._settings.docker_host, self._unix),
            loki=Loki(self._settings.loki_url, self._http),
            vm=VictoriaMetrics(self._settings.victoriametrics_url, self._http),
            logger=self.logger,
        )
        raw = build_graph(deps=deps, checkpointer=self._checkpointer)
        return LangGraphRunner(raw)

    @cached_property
    def ingest_uc(self) -> Ingest:
        return Ingest(self.knowledge_dir, self.store, self.embedder)

    @cached_property
    def decide_uc(self) -> Decide:
        return Decide(self.graph)

    @cached_property
    def investigate_uc(self) -> Investigate:
        return Investigate(self.graph)

    @cached_property
    def scheduler(self) -> Scheduler:
        return CeleryScheduler()
