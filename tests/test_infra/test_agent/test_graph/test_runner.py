import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import pytest
from heimdall.application.exceptions import RunNotWaiting, UnknownRun
from heimdall.application.models import RunEvent
from heimdall.domain.models import Action
from heimdall.infrastructure.agent import LangGraphRunner
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.graph.runner import BROKEN_PROPOSAL
from heimdall.infrastructure.agent.graph.state import GraphState
from heimdall.infrastructure.agent.llms import FakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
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


async def graph_without_proposal() -> Any:
    chat = FakeChatModel(
        [
            classify_turn(),
            AIMessage(content="Факты собраны."),
            diagnose_turn(),
            propose_turn(None),
        ]
    )
    return await _build(chat)


async def graph_that_waits_on_hitl() -> Any:
    return await _build(postgres_chat())


async def graph_with_restart(docker: FakeDocker) -> Any:
    return await _build(postgres_chat(), docker=docker)


async def _next_hitl(gen: AsyncIterator[RunEvent]) -> RunEvent:
    async for event in gen:
        if event.type == "hitl":
            return event
    msg = "expected hitl event"
    raise AssertionError(msg)


async def _interrupted_run(runner: LangGraphRunner) -> str:
    """Drive a run to its HITL interrupt, drop the generator, return run_id."""
    async with aclosing(runner.start(POSTGRES_QUESTION)) as gen:
        hitl = await _next_hitl(gen)
    assert hitl.run_id is not None
    return hitl.run_id


@pytest.mark.asyncio
async def test_ask_yields_report_without_hitl() -> None:
    runner = LangGraphRunner(await graph_without_proposal(), SilentLogger())
    events = [e async for e in runner.start("ping")]
    assert any(e.type == "report" and e.text for e in events)
    assert not any(e.type == "hitl" for e in events)


@pytest.mark.asyncio
async def test_second_ask_while_hitl_is_not_rejected_busy() -> None:
    runner = LangGraphRunner(await graph_that_waits_on_hitl(), SilentLogger())
    waiting = runner.start("first")
    first = await waiting.__anext__()
    while first.type != "hitl":
        first = await waiting.__anext__()

    second = runner.start("second")
    second_first = await second.__anext__()
    assert second_first.type != "busy"
    await second.aclose()

    await runner.decide(first.run_id, False)
    rest = [e async for e in waiting]
    assert any(e.type == "report" for e in rest)


@pytest.mark.asyncio
async def test_cancel_hitl_resumes_no_without_restart() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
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
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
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
    assert hitl.run_id not in runner._waiting

    follow_up = runner.start("ping")
    first = await follow_up.__anext__()
    assert first.type != "busy"
    await follow_up.aclose()


@pytest.mark.asyncio
async def test_runner_logs_start_and_done() -> None:
    logger = RecordingLogger()
    runner = LangGraphRunner(await graph_without_proposal(), logger)
    events = [e async for e in runner.start("ping\nline")]
    assert any(e.type == "report" for e in events)
    assert any("ask start" in line and "ping line" in line for line in logger.lines)
    assert any("ask done" in line and "run_id=" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_runner_logs_hitl_and_decide() -> None:
    logger = RecordingLogger()
    runner = LangGraphRunner(await graph_with_restart(FakeDocker()), logger)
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
    runner = LangGraphRunner(await graph_without_proposal(), logger)
    result = await runner.decide("missing", True)
    assert result == "unknown"
    assert any("decide unknown" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_resume_unknown_run_raises() -> None:
    runner = LangGraphRunner(await graph_without_proposal(), SilentLogger())
    # Twice: a rejected resume must not keep the run claimed.
    for _ in range(2):
        with pytest.raises(UnknownRun):
            await anext(runner.resume("missing", True))


@pytest.mark.asyncio
async def test_resume_finished_run_raises() -> None:
    runner = LangGraphRunner(await graph_without_proposal(), SilentLogger())
    events = [e async for e in runner.start("ping")]
    run_id = events[-1].run_id
    assert run_id is not None
    with pytest.raises(RunNotWaiting):
        await anext(runner.resume(run_id, True))


@pytest.mark.asyncio
async def test_resume_no_reports_without_restart() -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    run_id = await _interrupted_run(runner)

    events = [e async for e in runner.resume(run_id, False)]

    assert [e.type for e in events] == ["status", "report"]
    assert events[0].text == "confirm"
    assert "Команду не применял." in events[-1].text
    assert {e.run_id for e in events} == {run_id}
    assert docker.restart_calls == []
    with pytest.raises(RunNotWaiting):
        await anext(runner.resume(run_id, True))
    assert docker.restart_calls == []


@pytest.mark.asyncio
async def test_resume_yes_restarts_from_checkpoint_in_new_runner() -> None:
    """A second runner shares only the checkpointer with the first one."""
    docker = FakeDocker()
    graph = await graph_with_restart(docker)
    run_id = await _interrupted_run(LangGraphRunner(graph, SilentLogger()))

    other = LangGraphRunner(graph, SilentLogger())
    events = [e async for e in other.resume(run_id, True)]

    statuses = [e.text for e in events if e.type == "status"]
    assert statuses == ["confirm", "execute", "verify"]
    assert events[-1].type == "report"
    assert "Стало: healthy." in events[-1].text
    assert docker.restart_calls == ["gitea"]


@pytest.mark.asyncio
async def test_parallel_resume_restarts_once() -> None:
    """Both calls start before either saves a checkpoint; only one may run."""
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    run_id = await _interrupted_run(runner)

    async def resume() -> list[RunEvent]:
        return [e async for e in runner.resume(run_id, True)]

    first, second = await asyncio.gather(resume(), resume(), return_exceptions=True)

    results = (first, second)
    successes = [result for result in results if isinstance(result, list)]
    failures = [result for result in results if isinstance(result, RunNotWaiting)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert successes[0][-1].type == "report"
    assert docker.restart_calls == ["gitea"]


@pytest.mark.asyncio
async def test_resume_graph_failure_yields_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = FakeDocker()
    runner = LangGraphRunner(await graph_with_restart(docker), SilentLogger())
    run_id = await _interrupted_run(runner)

    async def broken_restart(container: str) -> None:
        raise RuntimeError("docker socket is gone")

    monkeypatch.setattr(docker, "restart", broken_restart)
    events = [e async for e in runner.resume(run_id, True)]

    assert events[-1].type == "error"
    assert events[-1].text == "docker socket is gone"
    assert events[-1].run_id == run_id


@pytest.mark.asyncio
async def test_interrupt_without_action_yields_error() -> None:
    async def confirm(state: GraphState) -> dict[str, object]:
        interrupt({"proposed_action": None})
        return {}

    graph = StateGraph(GraphState)
    graph.add_node("confirm", confirm)
    graph.add_edge(START, "confirm")
    graph.add_edge("confirm", END)
    runner = LangGraphRunner(graph.compile(MemorySaver()), SilentLogger())

    events = [e async for e in runner.start("ping")]

    assert [(e.type, e.text) for e in events] == [("error", BROKEN_PROPOSAL)]


@pytest.mark.asyncio
async def test_runner_logs_resume() -> None:
    logger = RecordingLogger()
    runner = LangGraphRunner(await graph_with_restart(FakeDocker()), logger)
    run_id = await _interrupted_run(runner)
    _ = [e async for e in runner.resume(run_id, False)]
    assert f"ask resume run_id={run_id} accepted=False" in logger.lines
