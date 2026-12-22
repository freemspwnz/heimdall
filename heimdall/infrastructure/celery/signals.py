from typing import Any

from celery.signals import worker_process_init


@worker_process_init.connect
def _warm(**kwargs: Any) -> None:
    from .tasks import ingest_knowledge

    ingest_knowledge.settings  # noqa: B018
    ingest_knowledge.logger  # noqa: B018
