import asyncio
import time
from collections.abc import AsyncIterator

from heimdall.application.exceptions import RunNotWaiting, UnknownRun
from heimdall.application.models import RunEvent, TaskResult
from heimdall.application.protocols import QueueManager

POLL_INTERVAL_SECONDS = 0.2
FIRST_EVENT_TIMEOUT_SECONDS = 15.0

WORKER_SILENT = "агент не ответил вовремя, проверьте heimdall-worker"
RUN_BROKEN = "выполнение прервалось"

_CLOSING_EVENTS = frozenset({"hitl", "report", "error"})
_OPEN_STATUSES = frozenset({"pending", "started"})


class RelayError(Exception):
    """The task cannot give a closing event; the text is shown to the user."""


async def relay_run(
    queue_manager: QueueManager, task_id: str
) -> AsyncIterator[RunEvent]:
    deadline = time.monotonic() + FIRST_EVENT_TIMEOUT_SECONDS
    sent = 0
    while True:
        status = await queue_manager.get_status(task_id)
        events = await queue_manager.get_progress(task_id) or []
        for event in events[sent:]:
            sent += 1
            yield event
            if event.type in _CLOSING_EVENTS:
                return
        if status.status not in _OPEN_STATUSES:
            raise _ended_early(status)
        if sent == 0 and time.monotonic() >= deadline:
            raise RelayError(WORKER_SILENT)
        await asyncio.sleep(POLL_INTERVAL_SECONDS)


def _ended_early(status: TaskResult) -> Exception:
    if status.reason == "unknown_run":
        return UnknownRun(status.task_id)
    if status.reason == "not_waiting":
        return RunNotWaiting(status.task_id)
    if status.error:
        return RelayError(f"{RUN_BROKEN}: {status.error}")
    return RelayError(RUN_BROKEN)
