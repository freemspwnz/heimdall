from .tasks import ingest_knowledge


class CeleryScheduler:
    def enqueue_ingest(self) -> str:
        return ingest_knowledge.delay().id
