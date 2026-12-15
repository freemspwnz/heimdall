import json
import re
from typing import Any

from heimdall.infrastructure.agent import GraphDeps, build_graph
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.tools.results import (
    ContainerInfo,
    DockerInspectResult,
    DockerLogsResult,
    DockerPsResult,
    DockerRestartResult,
    LokiQueryResult,
    MetricsQueryResult,
)
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from tests.support import SilentLogger, memory_store

_STATUS_RE = re.compile(
    r'"Status"\s*:\s*"(running|created|restarting|removing|paused|exited|dead)"'
)
_HEALTH_RE = re.compile(r'"Health"\s*:\s*\{[^{}]*"Status"\s*:\s*"([^"]+)"')


def _parse_inspect_fixture(payload: str) -> tuple[str, str | None]:
    try:
        parsed: object = json.loads(payload)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        state = parsed.get("State")
        if isinstance(state, dict):
            status = state.get("Status")
            health = ""
            health_block = state.get("Health")
            if isinstance(health_block, dict):
                raw = health_block.get("Status")
                if isinstance(raw, str):
                    health = raw
            return (
                status if isinstance(status, str) else "running",
                health or None,
            )
    status_match = _STATUS_RE.search(payload)
    health_match = _HEALTH_RE.search(payload)
    status = status_match.group(1) if status_match is not None else "running"
    health = health_match.group(1) if health_match is not None else None
    return status, health


class FakeDocker:
    def __init__(
        self,
        *,
        inspect_payload: str = '{"State": {"Health": {"Status": "unhealthy"}}}',
        logs_payload: str = "FATAL: sorry, too many clients already",
        ps_payload: str = "postgres running Up 6 days (unhealthy)",
        restart_error: str | None = None,
    ) -> None:
        self._status, self._health = _parse_inspect_fixture(inspect_payload)
        self._logs_payload = logs_payload
        self._ps_payload = ps_payload
        self._restart_error = restart_error
        self.ps_calls = 0
        self.inspect_calls: list[str] = []
        self.logs_calls: list[str] = []
        self.restart_calls: list[str] = []

    async def ps(self) -> DockerPsResult:
        self.ps_calls += 1
        return DockerPsResult(
            ok=True,
            summary=self._ps_payload,
            containers=[
                ContainerInfo(
                    container="postgres",
                    status="running",
                    health="unhealthy",
                )
            ],
        )

    async def inspect(self, container: str) -> DockerInspectResult:
        self.inspect_calls.append(container)
        return DockerInspectResult(
            ok=True,
            container=container,
            status=self._status,
            health=self._health,
            summary=(
                f"{container}, {self._status}"
                + (f", health={self._health}" if self._health else "")
            ),
        )

    async def logs(self, container: str, tail: int = 100) -> DockerLogsResult:
        self.logs_calls.append(container)
        return DockerLogsResult(
            ok=True,
            container=container,
            tail=tail,
            summary=f"{container}: last {tail} lines",
            lines=self._logs_payload,
        )

    async def restart(self, container: str) -> DockerRestartResult:
        self.restart_calls.append(container)
        if self._restart_error is not None:
            return DockerRestartResult(
                ok=False,
                container=container,
                error=self._restart_error,
            )
        return DockerRestartResult(
            ok=True,
            container=container,
            summary=f"{container}: restart requested",
        )


class FakeLoki:
    def __init__(self, payload: str = "FATAL: sorry, too many clients already") -> None:
        self._payload = payload
        self.queries: list[str] = []

    async def query(
        self,
        container: str,
        filter: str = "",
        since: str = "15m",
    ) -> LokiQueryResult:
        self.queries.append(container)
        empty = self._payload.strip() in {"", "no streams"}
        return LokiQueryResult(
            ok=True,
            container=container,
            filter=filter,
            since=since,
            query=f'{{container_name="{container}"}}',
            summary="no streams" if empty else f"{container}: lines",
            lines="" if empty else self._payload,
        )


class FakeVictoriaMetrics:
    def __init__(self, payload: str = "pg_up = 0") -> None:
        self._payload = payload
        self.queries: list[str] = []

    async def query(self, query: str = "", job: str = "") -> MetricsQueryResult:
        key = query or job
        self.queries.append(key)
        return MetricsQueryResult(
            ok=True,
            query=query,
            job=job,
            summary="1 series",
            series=self._payload,
        )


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
