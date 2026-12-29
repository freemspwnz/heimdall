from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from heimdall.infrastructure.taskiq import events, worker
from taskiq import TaskiqEvents, TaskiqState
from tests.support import SilentLogger


@pytest.fixture
def lifecycle(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace Container with a fake that records when it opens and closes."""
    log: list[str] = []

    @asynccontextmanager
    async def fake_open(*_args: object) -> AsyncIterator[SimpleNamespace]:
        log.append("open")
        yield SimpleNamespace(
            ingest_uc="ingest",
            investigate_uc="investigate",
            resume_uc="resume",
            logger=SilentLogger(),
        )
        log.append("close")

    monkeypatch.setattr(worker, "load_dotenv", lambda **_kwargs: None)
    monkeypatch.setattr(
        events,
        "WorkerSettings",
        lambda: SimpleNamespace(
            redis_url="redis://127.0.0.1:1/0",
            gigachat_credentials="secret",
            postgres_dsn="postgresql://x",
            log_level="INFO",
        ),
    )
    monkeypatch.setattr(events, "get_logger", lambda **_kwargs: SilentLogger())
    monkeypatch.setattr(events, "Container", SimpleNamespace(open=fake_open))
    return log


async def test_worker_opens_container_once_and_closes_the_same_one(
    lifecycle: list[str],
) -> None:
    state = TaskiqState()
    await events.worker_startup(state)
    assert lifecycle == ["open"]
    assert (state.ingest, state.investigate, state.resume) == (
        "ingest",
        "investigate",
        "resume",
    )
    await events.worker_shutdown(state)
    assert lifecycle == ["open", "close"]


async def test_shutdown_after_failed_startup_does_nothing(
    lifecycle: list[str],
) -> None:
    await events.worker_shutdown(TaskiqState())
    assert lifecycle == []


def test_build_worker_registers_tasks_and_lifecycle(
    lifecycle: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    broker = worker.build_worker()
    assert {"heimdall.ingest", "heimdall.ask", "heimdall.resume"} <= set(
        broker.get_all_tasks()
    )
    assert broker.event_handlers[TaskiqEvents.WORKER_STARTUP] == [events.worker_startup]
    assert broker.event_handlers[TaskiqEvents.WORKER_SHUTDOWN] == [
        events.worker_shutdown
    ]
    assert lifecycle == []
