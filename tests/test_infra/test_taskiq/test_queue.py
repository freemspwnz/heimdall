import time
from typing import Annotated, Any

import pytest
from heimdall.application.exceptions import (
    KnowledgeUnavailable,
    QueueManagerUnavailable,
    RunNotWaiting,
    UnknownRun,
)
from heimdall.application.models import RunEvent, TaskResult
from heimdall.infrastructure.taskiq.queue import TaskiqQueueManager
from redis.exceptions import ConnectionError as RedisConnectionError
from taskiq import Context, InMemoryBroker, TaskiqDepends
from taskiq.depends.progress_tracker import TaskProgress, TaskState
from tests.support import SilentLogger
from tests.task_runtime import memory_broker


async def _started() -> InMemoryBroker:
    broker = memory_broker()
    await broker.startup()
    return broker


def _queue(broker: InMemoryBroker) -> TaskiqQueueManager:
    return TaskiqQueueManager(broker, SilentLogger())


async def test_enqueue_passes_arguments_and_returns_unique_task_ids() -> None:
    broker = await _started()
    calls: list[tuple[Any, ...]] = []

    async def ask(question: str) -> None:
        calls.append(("ask", question))

    async def resume(run_id: str, accepted: bool) -> None:
        calls.append(("resume", run_id, accepted))

    broker.register_task(ask, "heimdall.ask")
    broker.register_task(resume, "heimdall.resume")
    queue = _queue(broker)

    first = await queue.enqueue_ask("ping")
    second = await queue.enqueue_resume("run-1", False)
    await broker.shutdown()

    assert calls == [("ask", "ping"), ("resume", "run-1", False)]
    assert first and second and first != second


async def test_only_ask_and_resume_have_a_start_deadline() -> None:
    broker = await _started()
    labels: dict[str, dict[str, Any]] = {}

    async def record(*_args: Any, context: Annotated[Context, TaskiqDepends()]) -> None:
        labels[context.message.task_name] = context.message.labels

    for name in ("heimdall.ask", "heimdall.resume", "heimdall.ingest"):
        broker.register_task(record, name)
    queue = _queue(broker)

    before = time.time()
    await queue.enqueue_ask("ping")
    await queue.enqueue_resume("run-1", True)
    await queue.enqueue_ingest()
    after = time.time()
    await broker.shutdown()

    for name in ("heimdall.ask", "heimdall.resume"):
        deadline = TaskiqQueueManager.TASK_START_DEADLINE_SECONDS
        queued_at = labels[name]["expires_at"] - deadline
        assert before - 0.001 <= queued_at <= after + 0.001
    assert "expires_at" not in labels["heimdall.ingest"]


async def test_ingest_status_success() -> None:
    broker = await _started()

    async def ingest() -> int:
        return 12

    broker.register_task(ingest, "heimdall.ingest")
    queue = _queue(broker)
    task_id = await queue.enqueue_ingest()
    status = await queue.get_status(task_id)
    await broker.shutdown()
    assert status == TaskResult(task_id=task_id, status="success", count=12)


async def test_ingest_status_failure_keeps_error_text() -> None:
    broker = await _started()

    async def ingest() -> int:
        raise KnowledgeUnavailable("knowledge directory is empty")

    broker.register_task(ingest, "heimdall.ingest")
    queue = _queue(broker)
    task_id = await queue.enqueue_ingest()
    status = await queue.get_status(task_id)
    await broker.shutdown()
    assert status == TaskResult(
        task_id=task_id,
        status="failure",
        error="knowledge directory is empty",
        reason="other",
    )


async def test_ingest_status_pending_then_started() -> None:
    broker = await _started()
    queue = _queue(broker)
    assert await queue.get_status("t") == TaskResult(task_id="t", status="pending")
    await broker.result_backend.set_progress(
        "t", TaskProgress(state=TaskState.STARTED, meta=None)
    )
    status = await queue.get_status("t")
    await broker.shutdown()
    assert status == TaskResult(task_id="t", status="started")


async def test_progress_is_none_until_written_then_full_feed() -> None:
    broker = await _started()
    queue = _queue(broker)
    assert await queue.get_progress("t") is None
    feed = [
        RunEvent(type="status", text="classify", run_id="run-1"),
        RunEvent(type="report", text="ok", run_id="run-1"),
    ]
    await broker.result_backend.set_progress(
        "t",
        TaskProgress(
            state=TaskState.STARTED,
            meta=[event.model_dump(mode="json") for event in feed],
        ),
    )
    progress = await queue.get_progress("t")
    await broker.shutdown()
    assert progress == feed


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (None, None),
        (UnknownRun("run-1"), "unknown_run"),
        (RunNotWaiting("run-1"), "not_waiting"),
        (RuntimeError("boom"), "other"),
    ],
)
async def test_run_status_keeps_failure_reason(
    error: Exception | None, reason: str | None
) -> None:
    broker = await _started()

    async def ask(question: str) -> None:
        del question
        if error is not None:
            raise error

    broker.register_task(ask, "heimdall.ask")
    queue = _queue(broker)
    assert await queue.get_status("missing") == TaskResult(
        task_id="missing", status="pending"
    )
    task_id = await queue.enqueue_ask("ping")
    status = await queue.get_status(task_id)
    await broker.shutdown()
    if error is None:
        assert status == TaskResult(task_id=task_id, status="success")
    else:
        assert status.status == "failure"
        assert status.reason == reason
        assert status.error == str(error)


async def test_queue_errors_become_queue_manager_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = await _started()
    queue = _queue(broker)

    async def broken(*_args: object) -> None:
        raise RedisConnectionError("connection refused")

    monkeypatch.setattr(broker, "kick", broken)
    monkeypatch.setattr(broker.result_backend, "is_result_ready", broken)
    monkeypatch.setattr(broker.result_backend, "get_progress", broken)

    with pytest.raises(QueueManagerUnavailable):
        await queue.enqueue_ask("ping")
    with pytest.raises(QueueManagerUnavailable):
        await queue.get_status("t")
    with pytest.raises(QueueManagerUnavailable):
        await queue.get_progress("t")
    await broker.shutdown()
