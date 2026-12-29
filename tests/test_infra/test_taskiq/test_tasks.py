from collections.abc import AsyncIterator
from typing import Any

import pytest
from heimdall.application.exceptions import KnowledgeUnavailable
from heimdall.application.models import RunEvent, TaskResult
from heimdall.application.use_cases import Investigate, Resume
from heimdall.infrastructure.agent import LangGraphRunner
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.taskiq.scheduler import TaskiqQueueManager
from taskiq import InMemoryBroker
from taskiq.depends.progress_tracker import TaskProgress
from tests.graph_factory import build_test_graph
from tests.support import (
    FakeDocker,
    FakeLoki,
    FakeVictoriaMetrics,
    RecordingLogger,
    SilentLogger,
    memory_store,
    postgres_chat,
)
from tests.task_runtime import memory_broker, register_worker_tasks

FEED = [
    RunEvent(type="status", text="classify", run_id="run-1"),
    RunEvent(type="status", text="retrieve", run_id="run-1"),
    RunEvent(type="report", text="ok", run_id="run-1"),
]


class FakeGraph:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    async def start(self, question: str) -> AsyncIterator[RunEvent]:
        self.calls.append(("start", question))
        for event in FEED:
            yield event

    async def resume(self, run_id: str, accepted: bool) -> AsyncIterator[RunEvent]:
        self.calls.append(("resume", run_id, accepted))
        for event in FEED:
            yield event


async def _worker(graph: Any) -> tuple[InMemoryBroker, TaskiqQueueManager]:
    broker = memory_broker()
    register_worker_tasks(broker)
    await broker.startup()
    broker.state.investigate = Investigate(graph)
    broker.state.resume = Resume(graph)
    broker.state.logger = SilentLogger()
    return broker, TaskiqQueueManager(broker, SilentLogger())


def _record_feed_sizes(
    broker: InMemoryBroker, monkeypatch: pytest.MonkeyPatch
) -> list[int]:
    sizes: list[int] = []
    original = broker.result_backend.set_progress

    async def record(task_id: str, progress: TaskProgress[Any]) -> None:
        if progress.meta is not None:
            sizes.append(len(progress.meta))
        await original(task_id, progress)

    monkeypatch.setattr(broker.result_backend, "set_progress", record)
    return sizes


async def test_ask_saves_growing_feed_on_every_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = FakeGraph()
    broker, queue = await _worker(graph)
    sizes = _record_feed_sizes(broker, monkeypatch)

    task_id = await queue.enqueue_ask("ping")
    progress = await queue.get_progress(task_id)
    status = await queue.get_status(task_id)
    await broker.shutdown()

    assert graph.calls == [("start", "ping")]
    assert sizes == [1, 2, 3]
    assert progress == FEED
    assert status == TaskResult(task_id=task_id, status="success")


async def test_resume_saves_growing_feed_on_every_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = FakeGraph()
    broker, queue = await _worker(graph)
    sizes = _record_feed_sizes(broker, monkeypatch)

    task_id = await queue.enqueue_resume("run-1", True)
    progress = await queue.get_progress(task_id)
    await broker.shutdown()

    assert graph.calls == [("resume", "run-1", True)]
    assert sizes == [1, 2, 3]
    assert progress == FEED


async def _runner(docker: FakeDocker) -> LangGraphRunner:
    graph = await build_test_graph(
        store=memory_store(),
        embedder=FakeEmbedder(),
        chat=postgres_chat(),
        docker=docker,
        loki=FakeLoki(),
        vm=FakeVictoriaMetrics(),
        logger=SilentLogger(),
    )
    return LangGraphRunner(graph, SilentLogger())


async def test_resume_failures_are_told_apart() -> None:
    docker = FakeDocker()
    broker, queue = await _worker(await _runner(docker))

    unknown = await queue.enqueue_resume("missing", True)
    unknown_status = await queue.get_status(unknown)
    assert (unknown_status.status, unknown_status.reason) == ("failure", "unknown_run")
    assert await queue.get_progress(unknown) is None

    asked = await queue.enqueue_ask("Что с postgres?")
    feed = await queue.get_progress(asked)
    assert feed is not None
    hitl = feed[-1]
    assert hitl.type == "hitl"
    assert hitl.run_id is not None

    first = await queue.enqueue_resume(hitl.run_id, True)
    assert await queue.get_status(first) == TaskResult(task_id=first, status="success")
    repeated = await queue.enqueue_resume(hitl.run_id, True)
    repeated_status = await queue.get_status(repeated)
    await broker.shutdown()
    assert (repeated_status.status, repeated_status.reason) == (
        "failure",
        "not_waiting",
    )
    assert docker.restart_calls == ["gitea"]


async def test_expired_tasks_do_not_reach_the_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = FakeGraph()
    broker, queue = await _worker(graph)
    logger = RecordingLogger()
    broker.state.logger = logger
    monkeypatch.setattr(TaskiqQueueManager, "TASK_START_DEADLINE_SECONDS", -1.0)

    ask_id = await queue.enqueue_ask("ping")
    resume_id = await queue.enqueue_resume("run-1", True)
    ask_status = await queue.get_status(ask_id)
    resume_status = await queue.get_status(resume_id)
    ask_progress = await queue.get_progress(ask_id)
    resume_progress = await queue.get_progress(resume_id)
    await broker.shutdown()

    assert graph.calls == []
    for status, progress in (
        (ask_status, ask_progress),
        (resume_status, resume_progress),
    ):
        assert (status.status, status.reason) == ("failure", "other")
        assert progress is None
    assert logger.lines == [
        f"task expired task=heimdall.ask task_id={ask_id}",
        f"task expired task=heimdall.resume task_id={resume_id}",
    ]


async def test_expired_resume_leaves_the_run_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = FakeDocker()
    broker, queue = await _worker(await _runner(docker))
    feed = await queue.get_progress(await queue.enqueue_ask("Что с postgres?"))
    assert feed is not None
    run_id = feed[-1].run_id
    assert run_id is not None

    with monkeypatch.context() as patch:
        patch.setattr(TaskiqQueueManager, "TASK_START_DEADLINE_SECONDS", -1.0)
        await queue.enqueue_resume(run_id, True)
    assert docker.restart_calls == []

    task_id = await queue.enqueue_resume(run_id, True)
    status = await queue.get_status(task_id)
    await broker.shutdown()
    assert status == TaskResult(task_id=task_id, status="success")
    assert docker.restart_calls == ["gitea"]


async def test_ingest_reports_started_and_logs_count() -> None:
    broker, queue = await _worker(FakeGraph())
    logger = RecordingLogger()
    seen: list[TaskResult] = []

    async def uc() -> int:
        task_id = next(iter(broker.result_backend.progress))
        seen.append(await queue.get_status(task_id))
        return 12

    broker.state.ingest = uc
    broker.state.logger = logger
    task_id = await queue.enqueue_ingest()
    status = await queue.get_status(task_id)
    await broker.shutdown()

    assert [item.status for item in seen] == ["started"]
    assert status == TaskResult(task_id=task_id, status="success", count=12)
    assert logger.lines == ["ingest task start", "ingest task done count=12"]


async def test_ingest_failure_is_logged_and_returned() -> None:
    broker, queue = await _worker(FakeGraph())
    logger = RecordingLogger()

    async def uc() -> int:
        raise KnowledgeUnavailable("empty")

    broker.state.ingest = uc
    broker.state.logger = logger
    task_id = await queue.enqueue_ingest()
    status = await queue.get_status(task_id)
    await broker.shutdown()

    assert status == TaskResult(
        task_id=task_id, status="failure", error="empty", reason="other"
    )
    assert logger.lines == ["ingest task start", "ingest task failed"]
