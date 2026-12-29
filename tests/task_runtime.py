"""Task queue for tests: runs tasks in this process, without Redis."""

import pickle
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from heimdall.application.exceptions import QueueManagerUnavailable
from heimdall.application.models import RunEvent, TaskResult
from heimdall.application.protocols import Graph
from heimdall.application.use_cases import Investigate, Resume
from heimdall.infrastructure.taskiq.queue import TaskiqQueueManager
from heimdall.infrastructure.taskiq.tasks import ask, ingest, resume
from taskiq import InMemoryBroker, TaskiqResult
from taskiq.brokers.inmemory_broker import InmemoryResultBackend
from taskiq.depends.progress_tracker import TaskProgress
from tests.support import SilentLogger


class RedisLikeResultBackend(InmemoryResultBackend[Any]):
    """Round-trips results the way RedisAsyncResultBackend does."""

    async def set_result(self, task_id: str, result: TaskiqResult[Any]) -> None:
        payload = pickle.loads(pickle.dumps(result.model_dump(mode="json")))
        await super().set_result(task_id, TaskiqResult[Any].model_validate(payload))

    async def set_progress(self, task_id: str, progress: TaskProgress[Any]) -> None:
        payload = pickle.loads(pickle.dumps(progress.model_dump(mode="json")))
        await super().set_progress(task_id, TaskProgress[Any].model_validate(payload))


def memory_broker(*, await_inplace: bool = True) -> InMemoryBroker:
    """In-process broker with a Redis-like result backend."""
    return InMemoryBroker(await_inplace=await_inplace).with_result_backend(
        RedisLikeResultBackend()
    )


def register_worker_tasks(broker: InMemoryBroker) -> None:
    broker.register_task(ingest, "heimdall.ingest")
    broker.register_task(ask, "heimdall.ask")
    broker.register_task(resume, "heimdall.resume")


@asynccontextmanager
async def graph_queue_manager(graph: Graph) -> AsyncIterator[TaskiqQueueManager]:
    """Real ask/resume tasks around a graph, running next to serve."""
    broker = memory_broker(await_inplace=False)
    register_worker_tasks(broker)
    await broker.startup()
    broker.state.investigate = Investigate(graph)
    broker.state.resume = Resume(graph)
    broker.state.logger = SilentLogger()
    try:
        yield TaskiqQueueManager(broker, SilentLogger())
    finally:
        await broker.shutdown()


@dataclass(frozen=True)
class Poll:
    """What the worker has published by one polling step."""

    events: Sequence[RunEvent] | None = None
    status: str = "pending"
    error: str | None = None
    reason: str | None = None


class FakeQueueManager:
    """Scripted queue: each status poll takes the next step, the last one repeats."""

    def __init__(
        self,
        polls: Sequence[Poll] = (Poll(),),
        *,
        ingest: TaskResult | None = None,
        unavailable: bool = False,
    ) -> None:
        self._polls = list(polls)
        self._current = self._polls[0]
        self._ingest = ingest or TaskResult(
            task_id="ingest-1", status="success", count=1
        )
        self.unavailable = unavailable
        self.calls: list[tuple[Any, ...]] = []

    async def enqueue_ingest(self) -> str:
        self._record("ingest")
        return self._ingest.task_id

    async def enqueue_ask(self, question: str) -> str:
        self._record("ask", question)
        return "ask-1"

    async def enqueue_resume(self, run_id: str, accepted: bool) -> str:
        self._record("resume", run_id, accepted)
        return "resume-1"

    async def get_status(self, task_id: str) -> TaskResult:
        self._guard()
        if task_id == self._ingest.task_id:
            return self._ingest
        self._current = self._polls.pop(0) if len(self._polls) > 1 else self._polls[0]
        poll = self._current
        return TaskResult(
            task_id=task_id,
            status=poll.status,  # type: ignore[arg-type]
            error=poll.error,
            reason=poll.reason,  # type: ignore[arg-type]
        )

    async def get_progress(self, task_id: str) -> list[RunEvent] | None:
        self._guard()
        if task_id == self._ingest.task_id:
            return None
        events = self._current.events
        return None if events is None else list(events)

    def _record(self, *call: Any) -> None:
        self._guard()
        self.calls.append(call)

    def _guard(self) -> None:
        if self.unavailable:
            raise QueueManagerUnavailable()
