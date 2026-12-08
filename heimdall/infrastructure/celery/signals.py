from typing import Any

from celery.signals import worker_process_init

from .tasks import ingest_knowledge


@worker_process_init.connect
def _warm(**kwargs: Any) -> None:
    ingest_knowledge.embedder  # noqa: B018
