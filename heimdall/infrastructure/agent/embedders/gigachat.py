import asyncio

from langchain_core.embeddings import Embeddings
from langchain_gigachat import GigaChatEmbeddings

from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.application.protocols import Logger

from ...settings import WorkerSettings


class GigaChatEmbedder(Embeddings):
    def __init__(
        self,
        embeddings: GigaChatEmbeddings,
        semaphore: asyncio.Semaphore,
        logger: Logger,
    ) -> None:
        self._embeddings = embeddings
        self._semaphore = semaphore
        self._logger = logger.bind(module=self.__class__.__name__)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._logger.debug("embed documents count={}", len(texts))
        try:
            return self._embeddings.embed_documents(texts)
        except Exception as exc:
            self._logger.exception("embed failed kind=documents")
            raise EmbeddingsUnavailable(str(exc)) from exc

    def embed_query(self, text: str) -> list[float]:
        self._logger.debug("embed query count=1")
        try:
            return self._embeddings.embed_query(text)
        except Exception as exc:
            self._logger.exception("embed failed kind=query")
            raise EmbeddingsUnavailable(str(exc)) from exc

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        async with self._semaphore:
            self._logger.debug("embed documents count={}", len(texts))
            try:
                return await self._embeddings.aembed_documents(texts)
            except Exception as exc:
                self._logger.exception("embed failed kind=documents")
                raise EmbeddingsUnavailable(str(exc)) from exc

    async def aembed_query(self, text: str) -> list[float]:
        async with self._semaphore:
            self._logger.debug("embed query count=1")
            try:
                return await self._embeddings.aembed_query(text)
            except Exception as exc:
                self._logger.exception("embed failed kind=query")
                raise EmbeddingsUnavailable(str(exc)) from exc


def build_giga_embedder(
    settings: WorkerSettings, semaphore: asyncio.Semaphore, logger: Logger
) -> GigaChatEmbedder:
    embeddings = GigaChatEmbeddings(
        base_url=settings.gigachat_base_url,
        credentials=settings.gigachat_credentials,
        scope=settings.gigachat_scope,
        model=settings.embedder_model,
        verify_ssl_certs=settings.gigachat_verify_ssl,
    )
    return GigaChatEmbedder(embeddings, semaphore, logger)
