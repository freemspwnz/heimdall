from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Self

import aiohttp
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_gigachat import GigaChat
from langchain_core.language_models import BaseChatModel

from heimdall.application.protocols import (
    Docker,
    Embedder,
    Logger,
    Loki,
    VectorStore,
    VictoriaMetrics,
)

from .aiohttp import DockerClient, GigaChatClient, LokiClient, VictoriaMetricsClient
from .embedders import GigaChatEmbedder, LocalEmbedder, load_sentence_transformer
from .logger import get_logger
from .settings import Settings
from .store import PgVectorStore


@dataclass(frozen=True)
class GraphDeps:
    retriever: VectorStore
    embedder: Embedder
    chat: BaseChatModel
    docker: Docker
    loki: Loki
    vm: VictoriaMetrics
    logger: Logger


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
    def embedder(self) -> Embedder:
        if self._settings.embedder == "gigachat":
            return GigaChatEmbedder(self._settings, self._gigachat)
        return LocalEmbedder(
            model=load_sentence_transformer(self._settings.local_embedder_model)
        )

    @cached_property
    def logger(self) -> Logger:
        return get_logger(self._settings)

    @cached_property
    def chat(self) -> BaseChatModel:
        return GigaChat(
            credentials=self._settings.gigachat_credentials,
            base_url=self._settings.gigachat_base_url,
            model=self._settings.gigachat_chat_model,
            scope=self._settings.gigachat_scope,
            verify_ssl_certs=self._settings.gigachat_verify_ssl,
        )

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
    def graph_deps(self) -> GraphDeps:
        return GraphDeps(
            retriever=self.store,
            embedder=self.embedder,
            chat=self.chat,
            docker=self.docker,
            loki=self.loki,
            vm=self.vm,
            logger=self.logger,
        )

    @cached_property
    def _gigachat(self) -> GigaChatClient:
        return GigaChatClient(self._settings, self._http)
