from typing import Any

from celery.signals import worker_process_init


@worker_process_init.connect
def _warm(**kwargs: Any) -> None:
    from ..agent.embedders.local import load_sentence_transformer
    from .tasks import ingest_knowledge

    settings = ingest_knowledge.settings
    ingest_knowledge.logger  # noqa: B018
    if settings.embedder_type == "local":
        load_sentence_transformer(settings.embedder_model)
