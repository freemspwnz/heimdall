import itertools
import json
from pathlib import Path
from typing import Self

from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.infrastructure.agent.splitters import MarkdownSplitter
from heimdall.infrastructure.agent.stores import InMemoryVectorStore
from heimdall.infrastructure.agent.tools.results import (
    ContainerInfo,
    DockerInspectResult,
    DockerLogsResult,
    DockerPsResult,
    DockerRestartResult,
    LokiQueryResult,
    MetricsQueryResult,
)
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ids = itertools.count()


class FakeDocker:
    def __init__(
        self,
        *,
        status: str = "running",
        health: str | None = "unhealthy",
        logs_payload: str = "FATAL: sorry, too many clients already",
        ps_payload: str = "postgres running Up 6 days (unhealthy)",
        restart_error: str | None = None,
    ) -> None:
        self._status = status
        self._health = health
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


def count_tool_messages(messages: list[object] | None) -> int:
    return sum(1 for m in messages or [] if isinstance(m, ToolMessage))


def non_preflight_tool_messages(
    messages: list[BaseMessage] | None,
) -> list[ToolMessage]:
    out: list[ToolMessage] = []
    for m in messages or []:
        if not isinstance(m, ToolMessage):
            continue
        if str(m.tool_call_id or "").startswith("preflight-"):
            continue
        out.append(m)
    return out


def _formatted(message: str, args: tuple[object, ...]) -> str:
    return message.format(*args) if args else message


def tool_call(tool: str, **args: object) -> dict:
    return {
        "name": tool,
        "args": dict(args),
        "id": f"call-{next(_ids)}",
        "type": "tool_call",
    }


def postgres_chat() -> FakeChatModel:
    return FakeChatModel(
        responses=[
            classify_turn(),
            *investigate_turns(
                tool_call("docker_inspect", container="gitea"),
                tool_call("loki_query", container="postgres"),
                tool_call("vm_query", query="pg_up"),
            ),
            diagnose_turn(0.9),
            propose_turn("gitea"),
            text_turn("Было: unhealthy. Сделали: рестарт. Стало: healthy."),
        ]
    )


def text_turn(content: str) -> AIMessage:
    return AIMessage(content=content)


def answer_turn(report: str) -> AIMessage:
    return text_turn(json.dumps({"report": report}, ensure_ascii=False))


def investigate_turns(*calls: dict) -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=list(calls)),
        text_turn("Факты собраны."),
    ]


def classify_turn(kind: str = "diagnose", *runbooks: str) -> AIMessage:
    return text_turn(
        json.dumps(
            {"question_kind": kind, "runbooks": list(runbooks)},
            ensure_ascii=False,
        )
    )


def diagnose_turn(
    confidence: object = 0.9,
    *,
    report: str = "Контейнер нездоров.",
) -> AIMessage:
    return text_turn(
        json.dumps(
            {
                "hypothesis": "Контейнер нездоров и рвёт соединения.",
                "confidence": confidence,
                "unknown": "метрики exporter недоступны",
                "report": report,
            },
            ensure_ascii=False,
        )
    )


def propose_turn(target: str | None, *, report: str = "Нужен рестарт.") -> AIMessage:
    action = (
        None
        if target is None
        else {
            "tool": "restart",
            "target": target,
            "reason": "контейнер нездоров",
            "risk": "рестарт рвёт активные соединения",
        }
    )
    return text_turn(
        json.dumps({"action": action, "report": report}, ensure_ascii=False)
    )


def memory_store(embedder: Embeddings | None = None) -> InMemoryVectorStore:
    return InMemoryVectorStore(embedder or FakeEmbedder(), SilentLogger())


async def runbook_store(
    files: dict[str, str], embedder: Embeddings | None = None
) -> InMemoryVectorStore:
    """Store filled the way ingest fills it: {"postgres.md": "<markdown>"}."""
    store = memory_store(embedder)
    await store.areplace_all(
        MarkdownSplitter(SilentLogger()).create_documents(
            list(files.values()),
            metadatas=[{"source": f"runbooks/{name}"} for name in files],
        )
    )
    return store


class SilentLogger:
    def trace(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def info(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def success(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def critical(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def exception(self, message: str, *args: object, **kwargs: object) -> None:
        return None

    def log(self, level: str, message: str, *args: object, **kwargs: object) -> None:
        return None

    def bind(self, **kwargs: object) -> Self:
        return self


class RecordingLogger(SilentLogger):
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.debug_lines: list[str] = []

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        self.debug_lines.append(_formatted(message, args))

    def info(self, message: str, *args: object, **kwargs: object) -> None:
        self.lines.append(_formatted(message, args))

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        self.lines.append(_formatted(message, args))

    def exception(self, message: str, *args: object, **kwargs: object) -> None:
        self.lines.append(_formatted(message, args))
