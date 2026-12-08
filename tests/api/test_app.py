import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from heimdall.application.use_cases import Decide, Ingest, Investigate
from heimdall.domain.models import Observation
from heimdall.infrastructure.agent import GraphDeps, LangGraphRunner, build_graph
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.infrastructure.agent.stores import InMemoryVectorStore
from heimdall.presentation.api import FastAPIDeps, create_app
from httpx import ASGITransport
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from tests.support import (
    SilentLogger,
    classify_turn,
    diagnose_turn,
    postgres_chat,
    propose_turn,
)

POSTGRES_QUESTION = "Что с postgres?"


class FakeDocker:
    def __init__(self) -> None:
        self.restart_calls: list[str] = []

    async def ps(self) -> Observation:
        return Observation(source="docker", ok=True, payload="postgres running")

    async def inspect(self, name: str) -> Observation:
        return Observation(
            source="docker",
            ok=True,
            payload='{"State": {"Status": "exited"}}',
        )

    async def logs(self, name: str, tail: int = 100) -> Observation:
        return Observation(source="docker", ok=True, payload="FATAL: too many clients")

    async def restart(self, name: str) -> Observation:
        self.restart_calls.append(name)
        return Observation(source="docker", ok=True, payload="")


class FakeLoki:
    async def query(self, logql: str, since: str = "15m") -> Observation:
        return Observation(source="loki", ok=True, payload="FATAL: too many clients")


class FakeVictoriaMetrics:
    async def query(self, metricsql: str) -> Observation:
        return Observation(source="victoriametrics", ok=True, payload="pg_up = 0")


def _build(chat: Any, docker: FakeDocker | None = None) -> Any:
    return build_graph(
        deps=GraphDeps(
            retriever=InMemoryVectorStore(),
            embedder=FakeEmbedder(),
            chat=chat,
            docker=docker if docker is not None else FakeDocker(),
            loki=FakeLoki(),
            vm=FakeVictoriaMetrics(),
            logger=SilentLogger(),
        ),
        checkpointer=MemorySaver(),
    )


def _app(
    graph: LangGraphRunner,
    *,
    knowledge_dir: Path | None = None,
) -> Any:
    store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    return create_app(
        deps=FastAPIDeps(
            ingest=Ingest(
                knowledge_dir or Path("docs/knowledge"),
                store,
                embedder,
            ),
            decide=Decide(graph),
            investigate=Investigate(graph),
            logger=SilentLogger(),
        )
    )


def graph_without_proposal() -> Any:
    chat = FakeChatModel(
        responses=[
            classify_turn(),
            AIMessage(content="Факты собраны."),
            diagnose_turn(),
            propose_turn(None),
        ]
    )
    return _build(chat)


def graph_with_restart(docker: FakeDocker) -> Any:
    return _build(postgres_chat(), docker=docker)


@pytest.mark.asyncio
async def test_health() -> None:
    app = _app(LangGraphRunner(graph_without_proposal()))
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_ask_sse_report() -> None:
    app = _app(LangGraphRunner(graph_without_proposal()))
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
    runner = LangGraphRunner(graph_with_restart(docker))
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
    app = _app(LangGraphRunner(graph_without_proposal()))
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/v1/runs/missing/resume",
            json={"decision": False},
        )
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_ask_disconnect_cancels_hitl() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(graph_with_restart(docker))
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
        if not runner._lock.locked() and not runner._waiting:
            break
        await asyncio.sleep(0.01)
    assert not runner._lock.locked()
    assert docker.restart_calls == []


@pytest.mark.asyncio
async def test_ingest_missing_directory_returns_400(tmp_path: Path) -> None:
    app = _app(
        LangGraphRunner(graph_without_proposal()),
        knowledge_dir=tmp_path / "missing",
    )
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/ingest")
    assert response.status_code == 400
    assert "knowledge directory not found" in response.json()["detail"]
