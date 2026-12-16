import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from heimdall.application.models import RunEvent
from heimdall.domain.models import Action
from heimdall.infrastructure.agent import GraphDeps, LangGraphRunner, build_graph
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.llms import FakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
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

POSTGRES_QUESTION = "Что с postgres?"


def _build(chat: Any, docker: FakeDocker | None = None) -> Any:
    return build_graph(
        deps=GraphDeps(
            store=memory_store(),
            embedder=FakeEmbedder(),
            chat=chat,
            docker=docker if docker is not None else FakeDocker(),
            loki=FakeLoki(),
            vm=FakeVictoriaMetrics(),
            logger=SilentLogger(),
        ),
        checkpointer=MemorySaver(),
    )


def graph_without_proposal() -> Any:
    chat = FakeChatModel(
        [
            classify_turn(),
            AIMessage(content="Факты собраны."),
            diagnose_turn(),
            propose_turn(None),
        ]
    )
    return _build(chat)


def graph_that_waits_on_hitl() -> Any:
    return _build(postgres_chat())


def graph_with_restart(docker: FakeDocker) -> Any:
    return _build(postgres_chat(), docker=docker)


async def _next_hitl(gen: AsyncIterator[RunEvent]) -> RunEvent:
    async for event in gen:
        if event.type == "hitl":
            return event
    msg = "expected hitl event"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_ask_yields_report_without_hitl() -> None:
    runner = LangGraphRunner(graph_without_proposal(), SilentLogger())
    events = [e async for e in runner.start("ping")]
    assert any(e.type == "report" and e.text for e in events)
    assert not any(e.type == "hitl" for e in events)


@pytest.mark.asyncio
async def test_second_ask_while_busy_yields_busy() -> None:
    runner = LangGraphRunner(graph_that_waits_on_hitl(), SilentLogger())
    gen = runner.start("first")
    first = await gen.__anext__()
    while first.type != "hitl":
        first = await gen.__anext__()
    busy = [e async for e in runner.start("second")]
    assert busy[0].type == "busy"
    await runner.decide(first.run_id, False)
    rest = [e async for e in gen]
    assert any(e.type == "report" for e in rest)


@pytest.mark.asyncio
async def test_cancel_hitl_resumes_no_without_restart() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(graph_with_restart(docker), SilentLogger())
    gen = runner.start(POSTGRES_QUESTION)
    hitl = await _next_hitl(gen)
    assert hitl.action is not None
    assert isinstance(hitl.action, Action)
    await runner.decide(hitl.run_id, False)
    rest = [e async for e in gen]
    assert docker.restart_calls == []
    assert any(e.type == "report" for e in rest)


@pytest.mark.asyncio
async def test_waiting_task_cancelled_resumes_no_without_restart() -> None:
    """Consumer/task cancel while awaiting HITL Future → treat as no."""
    docker = FakeDocker()
    runner = LangGraphRunner(graph_with_restart(docker), SilentLogger())
    gen = runner.start(POSTGRES_QUESTION)
    hitl = await _next_hitl(gen)
    assert hitl.run_id is not None

    async def drain_after_hitl() -> list[RunEvent]:
        return [e async for e in gen]

    task = asyncio.create_task(drain_after_hitl())
    done, _pending = await asyncio.wait({task}, timeout=0.05)
    assert not done, "drain should block on HITL Future"

    task.cancel()
    rest = await task

    assert docker.restart_calls == []
    assert any(e.type == "report" for e in rest)
    assert not runner._lock.locked()

    # Lock released: subsequent ask is not stuck on busy forever.
    follow_up_gen = runner.start("ping")
    first = await follow_up_gen.__anext__()
    assert first.type != "busy"
    await follow_up_gen.aclose()


@pytest.mark.asyncio
async def test_runner_logs_start_and_done() -> None:
    logger = RecordingLogger()
    runner = LangGraphRunner(graph_without_proposal(), logger)
    events = [e async for e in runner.start("ping\nline")]
    assert any(e.type == "report" for e in events)
    assert any("ask start" in line and "ping line" in line for line in logger.lines)
    assert any("ask done" in line and "run_id=" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_runner_logs_busy() -> None:
    logger = RecordingLogger()
    runner = LangGraphRunner(graph_that_waits_on_hitl(), logger)
    gen = runner.start("first")
    first = await gen.__anext__()
    while first.type != "hitl":
        first = await gen.__anext__()
    busy = [e async for e in runner.start("second")]
    assert busy[0].type == "busy"
    assert any("ask busy" in line for line in logger.lines)
    await runner.decide(first.run_id, False)
    _ = [e async for e in gen]


@pytest.mark.asyncio
async def test_runner_logs_hitl_and_decide() -> None:
    logger = RecordingLogger()
    runner = LangGraphRunner(graph_with_restart(FakeDocker()), logger)
    gen = runner.start(POSTGRES_QUESTION)
    hitl = await _next_hitl(gen)
    assert any(
        "ask hitl" in line and "run_id=" in line and "gitea" in line
        for line in logger.lines
    )
    result = await runner.decide(hitl.run_id, False)
    assert result == "ok"
    assert any(
        "decide ok" in line and "accepted=False" in line for line in logger.lines
    )
    _ = [e async for e in gen]


@pytest.mark.asyncio
async def test_runner_logs_decide_unknown() -> None:
    logger = RecordingLogger()
    runner = LangGraphRunner(graph_without_proposal(), logger)
    result = await runner.decide("missing", True)
    assert result == "unknown"
    assert any("decide unknown" in line for line in logger.lines)
