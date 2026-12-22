from typing import Any

from langchain_core.callbacks.manager import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from pydantic import ConfigDict, Field

from heimdall.application.protocols import Logger
from heimdall.infrastructure.constants import RETRIEVE_FETCH_K, RETRIEVE_TOP_K


class RerankRetriever(BaseRetriever):
    store: VectorStore
    compressor: BaseDocumentCompressor
    logger: Logger
    fetch_k: int = Field(default=RETRIEVE_FETCH_K, ge=1)
    top_k: int = Field(default=RETRIEVE_TOP_K, ge=1)

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    def model_post_init(self, context: Any, /) -> None:
        self._logger = self.logger.bind(module=self.__class__.__name__)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        del run_manager
        self._logger.debug("retrieve query={}", query)
        documents = self.store.similarity_search(query, k=self.fetch_k)
        self._logger.debug("retrieve fetched={}", len(documents))
        ranked = list(self.compressor.compress_documents(documents, query))
        kept = ranked[: self.top_k]
        self._logger.debug("retrieve kept={}", len(kept))
        return kept

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        del run_manager
        self._logger.debug("retrieve query={}", query)
        documents = await self.store.asimilarity_search(query, k=self.fetch_k)
        self._logger.debug("retrieve fetched={}", len(documents))
        ranked = list(await self.compressor.acompress_documents(documents, query))
        kept = ranked[: self.top_k]
        self._logger.debug("retrieve kept={}", len(kept))
        return kept
