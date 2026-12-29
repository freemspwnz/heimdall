import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from heimdall.application.exceptions import QueueManagerUnavailable
from heimdall.application.models import RunEvent, TaskResult
from heimdall.domain.models import Action
from heimdall.infrastructure.agent import LangGraphRunner
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.presentation.api import create_app, relay
from httpx import ASGITransport
from langchain_core.messages import AIMessage
from tests.graph_factory import build_test_graph
from tests.support import (
    FakeDocker,
    FakeLoki,
    FakeVictoriaMetrics,
    RecordingLogger,
    SilentLogger,
    classify_turn,
    diagnose_turn,
    memory_store,
    postgres_chat,
    propose_turn,
)
from tests.task_runtime import FakeQueueManager, Poll, graph_queue_manager

ACTION = Action(tool="restart", target="gitea", reason="нездоров", risk="обрыв")
STATUS = RunEvent(type="status", text="classify", run_id="run-1")
HITL = RunEvent(type="hitl", run_id="run-1", action=ACTION)
REPORT = RunEvent(type="report", text="Готово.", run_id="run-1")
POSTGRES_QUESTION = "Что с postgres?"
QUEUE_DOWN = str(QueueManagerUnavailable())


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relay, "POLL_INTERVAL_SECONDS", 0.01)


@asynccontextmanager
async def _client(
    queue_manager: FakeQueueManager,
    logger: SilentLogger | RecordingLogger | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(queue_manager=queue_manager, logger=logger or SilentLogger())
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    parsed = []
    for block in body.strip().split("\n\n"):
        event, data = block.split("\n")
        parsed.append(
            (event.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        )
    return parsed


class HangingQueueManager(FakeQueueManager):
    """Publishes one status, then the task never moves on."""

    def __init__(self) -> None:
        super().__init__([Poll([STATUS], status="started")])
        self.polled_again = asyncio.Event()
        self._reads = 0

    async def get_progress(self, task_id: str) -> list[RunEvent] | None:
        self._reads += 1
        if self._reads > 1:
            self.polled_again.set()
        return await super().get_progress(task_id)


async def _post_and_disconnect(
    queue_manager: HangingQueueManager,
    logger: RecordingLogger,
    url: str,
    payload: dict[str, object],
) -> None:
    async with _client(queue_manager, logger) as client:
        request = asyncio.create_task(client.post(url, json=payload))
        await asyncio.wait_for(queue_manager.polled_again.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request


async def _build(chat: Any, docker: FakeDocker | None = None) -> Any:
    return await build_test_graph(
        store=memory_store(),
        embedder=FakeEmbedder(),
        chat=chat,
        docker=docker if docker is not None else FakeDocker(),
        loki=FakeLoki(),
        vm=FakeVictoriaMetrics(),
        logger=SilentLogger(),
    )


async def graph_without_proposal() -> Any:
    chat = FakeChatModel(
        responses=[
            classify_turn(),
            AIMessage(content="Факты собраны."),
            diagnose_turn(),
            propose_turn(None),
        ]
    )
    return await _build(chat)


async def graph_with_restart(docker: FakeDocker) -> Any:
    return await _build(postgres_chat(), docker=docker)


async def test_health() -> None:
    async with _client(FakeQueueManager()) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_ask_streams_status_and_report() -> None:
    queue_manager = FakeQueueManager([Poll(), Poll([STATUS]), Poll([STATUS, REPORT])])
    logger = RecordingLogger()
    async with _client(queue_manager, logger) as client:
        response = await client.post("/v1/ask", json={"question": "ping"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert _events(response.text) == [
        (
            "status",
            {
                "type": "status",
                "text": "classify",
                "run_id": "run-1",
                "action": None,
            },
        ),
        (
            "report",
            {
                "type": "report",
                "text": "Готово.",
                "run_id": "run-1",
                "action": None,
            },
        ),
    ]
    assert queue_manager.calls == [("ask", "ping")]
    assert "ask queued task_id=ask-1" in logger.lines


async def test_ask_closes_on_hitl_then_resume_streams_report() -> None:
    asked = FakeQueueManager([Poll([STATUS, HITL])])
    async with _client(asked) as client:
        response = await client.post("/v1/ask", json={"question": "ping"})
    assert _events(response.text)[-1][0] == "hitl"
    assert _events(response.text)[-1][1]["run_id"] == "run-1"
    assert _events(response.text)[-1][1]["action"]["target"] == "gitea"

    resumed = FakeQueueManager([Poll(), Poll([STATUS]), Poll([STATUS, REPORT])])
    logger = RecordingLogger()
    async with _client(resumed, logger) as client:
        response = await client.post("/v1/resume/run-1", json={"decision": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert [name for name, _ in _events(response.text)] == ["status", "report"]
    assert resumed.calls == [("resume", "run-1", True)]
    assert "resume queued task_id=resume-1 run_id=run-1" in logger.lines


async def test_ask_reports_error_when_queue_is_down() -> None:
    async with _client(FakeQueueManager(unavailable=True)) as client:
        response = await client.post("/v1/ask", json={"question": "ping"})
    assert response.status_code == 200
    assert _events(response.text) == [
        (
            "error",
            {"type": "error", "text": QUEUE_DOWN, "run_id": None, "action": None},
        )
    ]


async def test_ask_reports_error_when_worker_is_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(relay, "FIRST_EVENT_TIMEOUT_SECONDS", 0.02)
    async with _client(FakeQueueManager([Poll()])) as client:
        response = await client.post("/v1/ask", json={"question": "ping"})
    assert _events(response.text) == [
        (
            "error",
            {
                "type": "error",
                "text": relay.WORKER_SILENT,
                "run_id": None,
                "action": None,
            },
        )
    ]


async def test_ask_reports_error_when_task_fails_midway() -> None:
    failed = Poll([STATUS], status="failure", error="boom", reason="other")
    queue_manager = FakeQueueManager([Poll([STATUS]), failed])
    async with _client(queue_manager) as client:
        response = await client.post("/v1/ask", json={"question": "ping"})
    assert _events(response.text)[-1] == (
        "error",
        {
            "type": "error",
            "text": f"{relay.RUN_BROKEN}: boom",
            "run_id": "run-1",
            "action": None,
        },
    )


@pytest.mark.parametrize(
    ("reason", "status_code", "detail"),
    [
        ("unknown_run", 404, "unknown run"),
        ("not_waiting", 409, "not waiting"),
        ("other", 503, "worker unavailable"),
    ],
)
async def test_resume_rejections(reason: Any, status_code: int, detail: str) -> None:
    queue_manager = FakeQueueManager(
        [Poll(), Poll(None, status="failure", reason=reason, error="gone")]
    )
    async with _client(queue_manager) as client:
        response = await client.post("/v1/resume/run-1", json={"decision": True})
    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


async def test_resume_returns_503_when_worker_is_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(relay, "FIRST_EVENT_TIMEOUT_SECONDS", 0.02)
    async with _client(FakeQueueManager([Poll()])) as client:
        response = await client.post("/v1/resume/run-1", json={"decision": True})
    assert response.status_code == 503
    assert response.json() == {"detail": "worker unavailable"}


async def test_resume_returns_503_when_queue_is_down() -> None:
    async with _client(FakeQueueManager(unavailable=True)) as client:
        response = await client.post("/v1/resume/run-1", json={"decision": True})
    assert response.status_code == 503
    assert response.json() == {"detail": "queue unavailable"}


async def test_resume_reports_error_when_task_fails_midway() -> None:
    failed = Poll([STATUS], status="failure", error="boom", reason="other")
    queue_manager = FakeQueueManager([Poll([STATUS]), failed])
    async with _client(queue_manager) as client:
        response = await client.post("/v1/resume/run-1", json={"decision": True})
    assert response.status_code == 200
    assert [name for name, _ in _events(response.text)] == ["status", "error"]


async def test_old_resume_path_is_gone() -> None:
    async with _client(FakeQueueManager()) as client:
        response = await client.post(
            "/v1/runs/missing/resume", json={"decision": False}
        )
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


async def test_ask_disconnect_logs_warning_without_resume() -> None:
    queue_manager = HangingQueueManager()
    logger = RecordingLogger()
    await _post_and_disconnect(queue_manager, logger, "/v1/ask", {"question": "ping"})
    assert "ask cancelled by client question='ping' run_id=run-1" in logger.lines
    assert queue_manager.calls == [("ask", "ping")]


async def test_resume_disconnect_logs_warning() -> None:
    queue_manager = HangingQueueManager()
    logger = RecordingLogger()
    await _post_and_disconnect(
        queue_manager, logger, "/v1/resume/run-1", {"decision": True}
    )
    assert "resume cancelled by client run_id=run-1" in logger.lines
    assert queue_manager.calls == [("resume", "run-1", True)]


async def test_ingest_queues_job() -> None:
    queue_manager = FakeQueueManager(
        ingest=TaskResult(task_id="queued-1", status="pending")
    )
    async with _client(queue_manager) as client:
        response = await client.post("/v1/ingest")
    assert response.status_code == 202
    assert response.json() == {"task_id": "queued-1"}
    assert queue_manager.calls == [("ingest",)]


async def test_ingest_returns_503_when_queue_is_down() -> None:
    async with _client(FakeQueueManager(unavailable=True)) as client:
        response = await client.post("/v1/ingest")
    assert response.status_code == 503
    assert response.json() == {"detail": "queue unavailable"}


async def test_ingest_status_returns_result() -> None:
    queue_manager = FakeQueueManager(
        ingest=TaskResult(task_id="queued-1", status="success", count=3)
    )
    logger = RecordingLogger()
    async with _client(queue_manager, logger) as client:
        response = await client.get("/v1/ingest/queued-1")
    assert response.status_code == 200
    assert response.json() == {
        "task_id": "queued-1",
        "status": "success",
        "count": 3,
        "error": None,
        "reason": None,
    }
    assert "ingest status task_id=queued-1 status=success count=3" in logger.debug_lines


async def test_ingest_status_logs_failure() -> None:
    queue_manager = FakeQueueManager(
        ingest=TaskResult(task_id="queued-1", status="failure", error="knowledge empty")
    )
    logger = RecordingLogger()
    async with _client(queue_manager, logger) as client:
        response = await client.get("/v1/ingest/queued-1")
    assert response.status_code == 200
    assert response.json()["status"] == "failure"
    assert (
        "ingest status task_id=queued-1 status=failure error=knowledge empty"
        in logger.lines
    )


async def test_ingest_status_logs_started() -> None:
    queue_manager = FakeQueueManager(
        ingest=TaskResult(task_id="queued-1", status="started")
    )
    logger = RecordingLogger()
    async with _client(queue_manager, logger) as client:
        response = await client.get("/v1/ingest/queued-1")
    assert response.json()["status"] == "started"
    assert "ingest status task_id=queued-1 status=started" in logger.debug_lines


async def test_resume_unknown_run_from_worker_returns_404() -> None:
    runner = LangGraphRunner(await graph_without_proposal(), SilentLogger())
    async with graph_queue_manager(runner) as queue_manager:
        app = create_app(queue_manager=queue_manager, logger=SilentLogger())
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await client.post("/v1/resume/missing", json={"decision": False})
    assert response.status_code == 404
    assert response.json() == {"detail": "unknown run"}


async def test_resume_finished_run_from_worker_returns_409() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    async with graph_queue_manager(runner) as queue_manager:
        app = create_app(queue_manager=queue_manager, logger=SilentLogger())
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            asked = await client.post("/v1/ask", json={"question": POSTGRES_QUESTION})
            run_id = json.loads(asked.text.strip().rsplit("data: ", 1)[1])["run_id"]
            first = await client.post(f"/v1/resume/{run_id}", json={"decision": True})
            second = await client.post(f"/v1/resume/{run_id}", json={"decision": True})
    assert first.status_code == 200
    assert "event: report" in first.text
    assert second.status_code == 409
    assert second.json() == {"detail": "not waiting"}
    assert docker.restart_calls == ["gitea"]
