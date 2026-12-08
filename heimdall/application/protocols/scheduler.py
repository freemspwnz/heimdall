from typing import Protocol


class Scheduler(Protocol):
    def enqueue_ingest(self) -> str:
        """Schedule an ingest job to be executed."""
        ...
