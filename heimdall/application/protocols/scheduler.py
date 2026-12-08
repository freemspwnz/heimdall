from typing import Protocol

from heimdall.application.models import TaskResult


class Scheduler(Protocol):
    def enqueue_ingest(self) -> str:
        """Schedule an ingest job to be executed."""
        ...

    def get_ingest_status(self, task_id: str) -> TaskResult:
        """Get the status of an ingest job."""
        ...
