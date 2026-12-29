import pytest
from heimdall.application.exceptions import RunNotWaiting, UnknownRun
from heimdall.application.models import RunEvent
from heimdall.infrastructure.taskiq.queue import TaskiqQueueManager
from heimdall.presentation.api import relay
from heimdall.presentation.api.relay import RelayError, relay_run
from tests.task_runtime import FakeQueueManager, Poll

FIRST = RunEvent(type="status", text="classify", run_id="run-1")
SECOND = RunEvent(type="status", text="retrieve", run_id="run-1")
REPORT = RunEvent(type="report", text="ok", run_id="run-1")


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relay, "POLL_INTERVAL_SECONDS", 0)


async def _collect(*polls: Poll) -> list[RunEvent]:
    return [event async for event in relay_run(FakeQueueManager(polls), "ask-1")]


async def test_only_new_events_are_relayed() -> None:
    events = await _collect(
        Poll(),
        Poll([FIRST]),
        Poll([FIRST]),
        Poll([FIRST, SECOND]),
        Poll([FIRST, SECOND, REPORT]),
    )
    assert events == [FIRST, SECOND, REPORT]


async def test_events_written_before_the_first_poll_are_not_lost() -> None:
    assert await _collect(Poll([FIRST, SECOND, REPORT])) == [FIRST, SECOND, REPORT]


async def test_progress_is_read_after_the_task_has_ended() -> None:
    events = await _collect(
        Poll([FIRST]),
        Poll([FIRST, SECOND, REPORT], status="success"),
    )
    assert events == [FIRST, SECOND, REPORT]


@pytest.mark.parametrize("closing", ["hitl", "report", "error"])
async def test_relay_stops_at_closing_event(closing: str) -> None:
    last = RunEvent(type=closing, run_id="run-1")  # type: ignore[arg-type]
    assert await _collect(Poll([FIRST, last, SECOND])) == [FIRST, last]


async def test_failed_task_raises_after_its_last_events() -> None:
    failed = Poll(
        [FIRST, SECOND], status="failure", error="redis is full", reason="other"
    )
    queue_manager = FakeQueueManager([Poll([FIRST]), failed])
    seen: list[RunEvent] = []
    with pytest.raises(RelayError, match="redis is full"):
        async for event in relay_run(queue_manager, "ask-1"):
            seen.append(event)
    assert seen == [FIRST, SECOND]


async def test_success_without_closing_event_raises() -> None:
    with pytest.raises(RelayError):
        await _collect(Poll([FIRST], status="success"))


async def test_rejected_resume_raises_its_reason() -> None:
    with pytest.raises(UnknownRun):
        await _collect(Poll(None, status="failure", reason="unknown_run"))
    with pytest.raises(RunNotWaiting):
        await _collect(Poll(None, status="failure", reason="not_waiting"))


async def test_silent_worker_raises_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(relay, "FIRST_EVENT_TIMEOUT_SECONDS", 0.01)
    with pytest.raises(RelayError, match="heimdall-worker"):
        await _collect(Poll())


def test_worker_deadline_ends_before_serve_gives_up() -> None:
    assert (
        TaskiqQueueManager.TASK_START_DEADLINE_SECONDS
        < relay.FIRST_EVENT_TIMEOUT_SECONDS
    )


async def test_timeout_covers_only_the_first_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(relay, "FIRST_EVENT_TIMEOUT_SECONDS", 0)
    events = await _collect(Poll([FIRST]), Poll([FIRST]), Poll([FIRST, REPORT]))
    assert events == [FIRST, REPORT]
