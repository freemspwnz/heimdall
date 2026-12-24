import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx
import pytest
from heimdall.application.models import RunEvent, TaskResult
from heimdall.application.use_cases import Decide, Investigate, Resume
from heimdall.infrastructure.agent import LangGraphRunner
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.presentation.api import FastAPIDeps, create_app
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


class FakeScheduler:
    def __init__(
        self,
        task_id: str = "test-task-id",
        count: int = 1,
        *,
        status: str = "success",
        error: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.count = count
        self.status = status
        self.error = error
        self.calls = 0

    def enqueue_ingest(self) -> str:
        self.calls += 1
        return self.task_id

    def get_ingest_status(self, task_id: str) -> TaskResult:
        if self.status == "success":
            return TaskResult(task_id, "success", count=self.count)
        if self.status == "failure":
            return TaskResult(task_id, "failure", error=self.error)
        if self.status == "started":
            return TaskResult(task_id, "started")
        return TaskResult(task_id, "pending")


POSTGRES_QUESTION = "Что с postgres?"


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


def _app(
    graph: Any,
    *,
    scheduler: FakeScheduler | None = None,
    logger: SilentLogger | RecordingLogger | None = None,
) -> Any:
    return create_app(
        deps=FastAPIDeps(
            decide=Decide(graph),
            investigate=Investigate(graph),
            resume=Resume(graph),
            scheduler=scheduler or FakeScheduler(),
            logger=logger or SilentLogger(),
        )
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


async def _interrupted_run(runner: LangGraphRunner) -> str:
    async with aclosing(runner.start(POSTGRES_QUESTION)) as events:
        async for event in events:
            if event.type == "hitl":
                assert event.run_id is not None
                return event.run_id
    raise AssertionError("run never reached HITL")


class HangingGraph:
    """Graph that emits one status and then never finishes."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def _hang(self) -> AsyncIterator[RunEvent]:
        yield RunEvent(type="status", text="node", run_id="run-1")
        self.started.set()
        await asyncio.Event().wait()

    def start(self, question: str) -> AsyncIterator[RunEvent]:
        return self._hang()

    def resume(self, run_id: str, accepted: bool) -> AsyncIterator[RunEvent]:
        return self._hang()


async def _post_and_disconnect(
    app: Any, graph: HangingGraph, url: str, payload: dict[str, object]
) -> None:
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        request = asyncio.create_task(client.post(url, json=payload))
        await asyncio.wait_for(graph.started.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request


@pytest.mark.asyncio
async def test_health() -> None:
    app = _app(LangGraphRunner(await graph_without_proposal(), SilentLogger()))
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_ask_sse_report() -> None:
    app = _app(LangGraphRunner(await graph_without_proposal(), SilentLogger()))
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream("POST", "/v1/ask", json={"question": "ping"}) as resp:
            assert resp.status_code == 200
            body = "".join([chunk async for chunk in resp.aiter_text()])
    assert "event: report" in body


@pytest.mark.asyncio
async def test_ask_hitl_then_resume_yes() -> None:
    """Resume must run concurrently: httpx ASGITransport buffers the SSE body
    until the ask ASGI call finishes, so POST-from-inside-aiter_lines deadlocks.
    """
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    app = _app(runner)

    async def resume_when_waiting() -> None:
        for _ in range(200):
            waiting = runner._waiting
            if waiting:
                run_id = next(iter(waiting))
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    r = await client.post(
                        f"/v1/runs/{run_id}/resume",
                        json={"decision": True},
                    )
                assert r.status_code == 204
                return
            await asyncio.sleep(0.01)
        msg = "run never entered HITL wait"
        raise AssertionError(msg)

    resume_task = asyncio.create_task(resume_when_waiting())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "POST", "/v1/ask", json={"question": POSTGRES_QUESTION}
        ) as resp:
            assert resp.status_code == 200
            body = "".join([chunk async for chunk in resp.aiter_text()])
    await resume_task
    assert "event: hitl" in body
    assert "event: report" in body
    assert docker.restart_calls == ["gitea"]


@pytest.mark.asyncio
async def test_resume_unknown_run_returns_404() -> None:
    app = _app(LangGraphRunner(await graph_without_proposal(), SilentLogger()))
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/v1/runs/missing/resume",
            json={"decision": False},
        )
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_resume_streams_report_then_rejects_repeat() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    run_id = await _interrupted_run(runner)
    transport = ASGITransport(app=_app(runner))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.post(f"/v1/resume/{run_id}", json={"decision": True})
        second = await client.post(f"/v1/resume/{run_id}", json={"decision": True})
    assert first.status_code == 200
    assert first.headers["content-type"].startswith("text/event-stream")
    assert "event: status" in first.text
    assert "event: report" in first.text
    assert "event: hitl" not in first.text
    assert second.status_code == 409
    assert second.json() == {"detail": "not waiting"}
    assert docker.restart_calls == ["gitea"]


@pytest.mark.asyncio
async def test_parallel_resume_returns_409_and_restarts_once() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    run_id = await _interrupted_run(runner)
    transport = ASGITransport(app=_app(runner))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        responses = await asyncio.gather(
            *(
                client.post(f"/v1/resume/{run_id}", json={"decision": True})
                for _ in range(3)
            )
        )
    assert sorted(r.status_code for r in responses) == [200, 409, 409]
    assert docker.restart_calls == ["gitea"]


@pytest.mark.asyncio
async def test_resume_stream_unknown_run_returns_404() -> None:
    app = _app(LangGraphRunner(await graph_without_proposal(), SilentLogger()))
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post("/v1/resume/missing", json={"decision": False})
    assert r.status_code == 404
    assert r.json() == {"detail": "unknown run"}


@pytest.mark.asyncio
async def test_resume_disconnect_logs_warning() -> None:
    graph = HangingGraph()
    logger = RecordingLogger()
    await _post_and_disconnect(
        _app(graph, logger=logger), graph, "/v1/resume/run-1", {"decision": True}
    )
    assert "resume cancelled by client run_id=run-1" in logger.lines


@pytest.mark.asyncio
async def test_ask_disconnect_cancels_hitl() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    app = _app(runner)

    async def do_ask() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            async with client.stream(
                "POST", "/v1/ask", json={"question": POSTGRES_QUESTION}
            ) as resp:
                async for _chunk in resp.aiter_text():
                    pass

    ask_task = asyncio.create_task(do_ask())
    for _ in range(200):
        if runner._waiting:
            break
        await asyncio.sleep(0.01)
    assert runner._waiting, "expected HITL wait before cancel"
    ask_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ask_task
    for _ in range(200):
        if not runner._waiting:
            break
        await asyncio.sleep(0.01)
    assert not runner._waiting
    assert docker.restart_calls == []


@pytest.mark.asyncio
async def test_ingest_queues_job() -> None:
    scheduler = FakeScheduler(task_id="queued-1")
    app = _app(
        LangGraphRunner(await graph_without_proposal(), SilentLogger()),
        scheduler=scheduler,
    )
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/ingest")
    assert response.status_code == 202
    assert response.json() == {"task_id": "queued-1"}
    assert scheduler.calls == 1


@pytest.mark.asyncio
async def test_ingest_status_returns_result() -> None:
    scheduler = FakeScheduler(task_id="queued-1", count=3)
    logger = RecordingLogger()
    app = _app(
        LangGraphRunner(await graph_without_proposal(), SilentLogger()),
        scheduler=scheduler,
        logger=logger,
    )
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/v1/ingest/queued-1")
    assert response.status_code == 200
    assert response.json() == {
        "task_id": "queued-1",
        "status": "success",
        "count": 3,
        "error": None,
    }
    assert any(
        "ingest status" in line
        and "queued-1" in line
        and "success" in line
        and "count=3" in line
        for line in logger.debug_lines
    )


@pytest.mark.asyncio
async def test_ingest_status_logs_failure() -> None:
    scheduler = FakeScheduler(
        task_id="queued-1", status="failure", error="knowledge empty"
    )
    logger = RecordingLogger()
    app = _app(
        LangGraphRunner(await graph_without_proposal(), SilentLogger()),
        scheduler=scheduler,
        logger=logger,
    )
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/v1/ingest/queued-1")
    assert response.status_code == 200
    assert response.json()["status"] == "failure"
    assert any(
        "ingest status" in line and "failure" in line and "knowledge empty" in line
        for line in logger.lines
    )


@pytest.mark.asyncio
async def test_ingest_status_logs_started() -> None:
    scheduler = FakeScheduler(task_id="queued-1", status="started")
    logger = RecordingLogger()
    app = _app(
        LangGraphRunner(await graph_without_proposal(), SilentLogger()),
        scheduler=scheduler,
        logger=logger,
    )
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/v1/ingest/queued-1")
    assert response.json()["status"] == "started"
    assert any(
        "ingest status" in line and "started" in line for line in logger.debug_lines
    )
