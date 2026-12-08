from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import cached_property
from pathlib import Path
from typing import Any, Self

import aiohttp
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from heimdall.application.protocols import (
    ChatModel,
    Docker,
    Graph,
    Logger,
    Loki,
    VectorStore,
    VictoriaMetrics,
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
from .aiohttp import DockerClient, LokiClient, VictoriaMetricsClient
from .logger import get_logger
from .settings import Settings


class Container:
    def __init__(
        self,
        settings: Settings,
        http: aiohttp.ClientSession,
        docker_http: aiohttp.ClientSession,
        checkpointer: AsyncSqliteSaver,
    ) -> None:
        self._settings = settings
        self._http = http
        self._docker_http = docker_http
        self._checkpointer = checkpointer

    @classmethod
    @asynccontextmanager
    async def open(cls, settings: Settings) -> AsyncIterator[Self]:
        async with AsyncExitStack() as stack:
            http = await stack.enter_async_context(aiohttp.ClientSession())
            docker_http = await stack.enter_async_context(
                aiohttp.ClientSession(
                    connector=aiohttp.UnixConnector(
                        path=settings.docker_socket_path,
                    )
                )
            )
            checkpointer = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(settings.checkpoint_path)
            )
            yield cls(settings, http, docker_http, checkpointer)

    @cached_property
    def store(self) -> VectorStore:
        return PgVectorStore(self._settings.postgres_dsn)

    @cached_property
    def embedder(self) -> Embeddings:
        if self._settings.embedder == "gigachat":
            return build_giga_embedder(self._settings, self.logger)
        return LocalEmbedder(
            model=load_sentence_transformer(self._settings.local_embedder_model),
            logger=self.logger,
        )

    @cached_property
    def logger(self) -> Logger:
        return get_logger(self._settings)

    @cached_property
    def chat(self) -> ChatModel:
        return build_giga_chat(self._settings, self.logger)

    @cached_property
    def docker(self) -> Docker:
        return DockerClient(self._settings.docker_host, self._docker_http)

    @cached_property
    def loki(self) -> Loki:
        return LokiClient(self._settings.loki_url, self._http)

    @cached_property
    def vm(self) -> VictoriaMetrics:
        return VictoriaMetricsClient(self._settings.victoriametrics_url, self._http)

    @property
    def checkpointer(self) -> BaseCheckpointSaver[Any]:
        return self._checkpointer

    @cached_property
    def knowledge_dir(self) -> Path:
        return Path(self._settings.knowledge_dir)

    @cached_property
    def graph(self) -> Graph:
        deps = GraphDeps(
            retriever=self.store,
            embedder=self.embedder,
            chat=self.chat,
            docker=self.docker,
            loki=self.loki,
            vm=self.vm,
            logger=self.logger,
        )
        raw = build_graph(deps=deps, checkpointer=self.checkpointer)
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
