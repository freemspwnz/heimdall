from typing import Any

from heimdall.domain.models import Observation
from heimdall.infrastructure.agent import GraphDeps, build_graph
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from tests.support import SilentLogger, memory_store


class FakeDocker:
    def __init__(
        self,
        *,
        inspect_payload: str = '{"State": {"Health": {"Status": "unhealthy"}}}',
        logs_payload: str = "FATAL: sorry, too many clients already",
        ps_payload: str = "postgres running Up 6 days (unhealthy)",
        restart_error: str | None = None,
    ) -> None:
        self._inspect_payload = inspect_payload
        self._logs_payload = logs_payload
        self._ps_payload = ps_payload
        self._restart_error = restart_error
        self.ps_calls = 0
        self.inspect_calls: list[str] = []
        self.logs_calls: list[str] = []
        self.restart_calls: list[str] = []

    async def ps(self) -> Observation:
        self.ps_calls += 1
        return Observation(source="docker", ok=True, payload=self._ps_payload)

    async def inspect(self, name: str) -> Observation:
        self.inspect_calls.append(name)
        return Observation(source="docker", ok=True, payload=self._inspect_payload)

    async def logs(self, name: str, tail: int = 100) -> Observation:
        self.logs_calls.append(name)
        return Observation(source="docker", ok=True, payload=self._logs_payload)

    async def restart(self, name: str) -> Observation:
        self.restart_calls.append(name)
        if self._restart_error is not None:
            return Observation(
                source="docker",
                ok=False,
                payload="",
                error=self._restart_error,
            )
        return Observation(source="docker", ok=True, payload="")


class FakeLoki:
    def __init__(self, payload: str = "FATAL: sorry, too many clients already") -> None:
        self._payload = payload
        self.queries: list[str] = []

    async def query(self, logql: str, since: str = "15m") -> Observation:
        self.queries.append(logql)
        return Observation(source="loki", ok=True, payload=self._payload)


class FakeVictoriaMetrics:
    def __init__(self, payload: str = "pg_up = 0") -> None:
        self._payload = payload
        self.queries: list[str] = []

    async def query(self, metricsql: str) -> Observation:
        self.queries.append(metricsql)
        return Observation(source="victoriametrics", ok=True, payload=self._payload)


async def make_graph(
    chat: BaseChatModel,
    *,
    docker: FakeDocker,
    loki: FakeLoki,
    vm: FakeVictoriaMetrics,
    embedder: Any | None = None,
    seed: bool = True,
) -> Any:
    emb = embedder if embedder is not None else FakeEmbedder()
    store = memory_store(emb)
    if seed:
        await store.areplace_all(
            [
                Document(
                    page_content="Рестарт postgres рвёт активные соединения.",
                    metadata={"source": "runbooks/postgres.md"},
                ),
                Document(
                    page_content="Туннель локально это 3x-ui.",
                    metadata={"source": "runbooks/tunnel.md"},
                ),
            ]
        )
    return build_graph(
        deps=GraphDeps(
            retriever=store,
            embedder=emb,
            chat=chat,
            docker=docker,
            loki=loki,
            vm=vm,
            logger=SilentLogger(),
        ),
        checkpointer=MemorySaver(),
    )
