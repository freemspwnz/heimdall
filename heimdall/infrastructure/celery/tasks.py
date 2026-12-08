import asyncio
from pathlib import Path

from celery import Task
from langchain_core.embeddings import Embeddings

from heimdall.application.protocols import Logger
from heimdall.application.use_cases import Ingest

from ..agent.embedders import (
    LocalEmbedder,
    build_giga_embedder,
    load_sentence_transformer,
)
from ..agent.stores import PgVectorStore
from ..logger import get_logger
from ..settings import Settings
from .app import app


class IngestTask(Task[[], int]):
    autoretry_for = ()
    _embedder: Embeddings | None = None
    _store: PgVectorStore | None = None
    _logger: Logger | None = None
    _settings: Settings | None = None

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = Settings()
        return self._settings

    @property
    def embedder(self) -> Embeddings:
        if self._embedder is None:
            self._embedder = (
                build_giga_embedder(self.settings, self.logger)
                if self.settings.embedder == "gigachat"
                else LocalEmbedder(
                    model=load_sentence_transformer(self.settings.local_embedder_model),
                    logger=self.logger,
                )
            )
        return self._embedder

    @property
    def store(self) -> PgVectorStore:
        if self._store is None:
            self._store = PgVectorStore(self.settings.postgres_dsn)
        return self._store

    @property
    def logger(self) -> Logger:
        if self._logger is None:
            self._logger = get_logger(self.settings)
        return self._logger


@app.task(base=IngestTask, bind=True, name="heimdall.ingest_knowledge")
def ingest_knowledge(self: IngestTask) -> int:
    return asyncio.run(
        Ingest(Path(self.settings.knowledge_dir), self.store, self.embedder)()
    )
