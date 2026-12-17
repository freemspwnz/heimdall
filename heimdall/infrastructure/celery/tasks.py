import asyncio
from pathlib import Path

from celery import Task
from langchain_core.embeddings import Embeddings

from heimdall.application.protocols import Logger
from heimdall.application.use_cases import Ingest

from ..agent.embedders import build_embedder
from ..agent.splitters import MarkdownSplitter
from ..agent.stores import open_pgvectorstore
from ..logger import get_logger
from ..settings import Settings
from .app import app


class IngestTask(Task[[], int]):
    autoretry_for = ()
    _settings: Settings | None = None
    _embedder: Embeddings | None = None
    _logger: Logger | None = None

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = Settings()
        return self._settings

    @property
    def embedder(self) -> Embeddings:
        if self._embedder is None:
            self._embedder = build_embedder(
                self.settings, asyncio.Semaphore(1), self.logger
            )
        return self._embedder

    @property
    def logger(self) -> Logger:
        if self._logger is None:
            self._logger = get_logger(self.settings)
        return self._logger

    async def _run(self) -> int:
        self.logger.info("ingest task start")
        try:
            async with open_pgvectorstore(
                self.settings.postgres_dsn, self.embedder, self.logger
            ) as store:
                count = await Ingest(
                    Path(self.settings.knowledge_dir),
                    store,
                    MarkdownSplitter(self.logger),
                    self.logger,
                )()
        except Exception:
            self.logger.exception("ingest task failed")
            raise
        self.logger.info("ingest task done count={}", count)
        return count


@app.task(base=IngestTask, bind=True, name="heimdall.ingest_knowledge")
def ingest_knowledge(self: IngestTask) -> int:
    return asyncio.run(self._run())
