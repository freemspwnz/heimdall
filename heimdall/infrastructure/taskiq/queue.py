import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, ClassVar, Literal

from redis import RedisError
from taskiq import AsyncBroker, TaskiqError
from taskiq.depends.progress_tracker import TaskState
from taskiq.kicker import AsyncKicker

from heimdall.application.exceptions import (
    QueueManagerUnavailable,
    RunNotWaiting,
    UnknownRun,
)
from heimdall.application.models import RunEvent, TaskResult
from heimdall.application.protocols import Logger

from .broker import build_broker


class TaskiqQueueManager:
    TASK_START_DEADLINE_SECONDS: ClassVar[float] = 10.0

    def __init__(
        self,
        broker: AsyncBroker,
        logger: Logger,
    ):
        self._broker = broker
        self._backend = self._broker.result_backend
        self._logger = logger.bind(module=self.__class__.__name__)
        self._logger.debug(
            "initialized {module} with broker {broker}",
            module=self.__class__.__name__,
            broker=self._broker,
        )

    async def enqueue_ingest(self) -> str:
        return await self._enqueue("heimdall.ingest")

    async def enqueue_ask(self, question: str) -> str:
        return await self._enqueue("heimdall.ask", question, labels=self._expires_at())

    async def enqueue_resume(self, run_id: str, accepted: bool) -> str:
        return await self._enqueue(
            "heimdall.resume", run_id, accepted, labels=self._expires_at()
        )

    async def _enqueue(
        self, task_name: str, *args: Any, labels: dict[str, float] | None = None
    ) -> str:
        kicker: AsyncKicker[Any, Any] = AsyncKicker(
            task_name=task_name, broker=self._broker, labels=labels or {}
        )
        with self._translate_errors():
            task = await kicker.kiq(*args)
        self._logger.debug("enqueued task={} task_id={}", task_name, task.task_id)
        return task.task_id

    async def get_status(self, task_id: str) -> TaskResult:
        with self._translate_errors():
            if await self._backend.is_result_ready(task_id):
                result = await self._backend.get_result(task_id)
                if result.is_err:
                    return TaskResult(
                        task_id=task_id,
                        status="failure",
                        error=str(result.error),
                        reason=self._failure_reason(result.error),
                    )
                value = result.return_value
                if isinstance(value, int):
                    return TaskResult(task_id=task_id, status="success", count=value)
                if value is None:
                    return TaskResult(task_id=task_id, status="success")
                return TaskResult(
                    task_id=task_id,
                    status="failure",
                    error=f"unexpected result: {value!r}",
                    reason="other",
                )
            progress = await self._backend.get_progress(task_id)
        if progress is not None and progress.state == TaskState.STARTED:
            return TaskResult(task_id=task_id, status="started")
        return TaskResult(task_id=task_id, status="pending")

    async def get_progress(self, task_id: str) -> list[RunEvent] | None:
        with self._translate_errors():
            progress = await self._backend.get_progress(task_id)
        if progress is None or progress.meta is None:
            return None
        return [RunEvent.model_validate(payload) for payload in progress.meta]

    @staticmethod
    def _failure_reason(
        error: BaseException | None,
    ) -> Literal["unknown_run", "not_waiting", "other"]:
        if isinstance(error, UnknownRun):
            return "unknown_run"
        if isinstance(error, RunNotWaiting):
            return "not_waiting"
        return "other"

    @staticmethod
    def _expires_at() -> dict[str, float]:
        return {
            "expires_at": time.time() + TaskiqQueueManager.TASK_START_DEADLINE_SECONDS
        }

    @contextmanager
    def _translate_errors(self) -> Iterator[None]:
        try:
            yield
        except (TaskiqError, RedisError) as exc:
            self._logger.exception("task queue is unavailable")
            raise QueueManagerUnavailable() from exc


@asynccontextmanager
async def build_queue_manager(
    redis_url: str, logger: Logger
) -> AsyncIterator[TaskiqQueueManager]:
    broker = build_broker(redis_url)
    await broker.startup()
    try:
        yield TaskiqQueueManager(broker, logger)
    finally:
        await broker.shutdown()
