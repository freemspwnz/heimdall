from typing import Protocol

from ..models import RunEvent, TaskResult


class Scheduler(Protocol):
    async def enqueue_ask(self, query: str) -> str:
        """Schedule an ask task to be executed."""

    async def enqueue_resume(self, run_id: str, accepted: bool) -> str:
        """Schedule a resume task to be executed."""

    async def enqueue_ingest(self) -> str:
        """Schedule an ingest task to be executed."""

    # TODO: gotta return TaskStatus or smth like that instead of TaskResult
    async def get_status(self, task_id: str) -> TaskResult:
        """Get the status of a task."""

    # TODO: change return type to smth like TaskProgress[T]
    async def get_progress(self, task_id: str) -> list[RunEvent] | None:
        """Get the progress of a task."""
