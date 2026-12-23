from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore as LCInMemoryVectorStore

from heimdall.application.protocols import Logger


class InMemoryVectorStore(LCInMemoryVectorStore):
    def __init__(self, embedding: Embeddings, logger: Logger) -> None:
        super().__init__(embedding)
        self._logger = logger.bind(module=self.__class__.__name__)

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> Self:
        logger = kwargs.pop("logger", None)
        if logger is None:
            raise TypeError("logger is required")
        store = cls(embedding=embedding, logger=logger)
        store.add_texts(texts=texts, metadatas=metadatas, ids=ids, **kwargs)
        return store

    @classmethod
    async def afrom_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> Self:
        logger = kwargs.pop("logger", None)
        if logger is None:
            raise TypeError("logger is required")
        store = cls(embedding=embedding, logger=logger)
        await store.aadd_texts(texts=texts, metadatas=metadatas, ids=ids, **kwargs)
        return store

    def add_documents(
        self, documents: list[Document], ids: list[str] | None = None, **kwargs: Any
    ) -> list[str]:
        self._logger.debug("vector add count={}", len(documents))
        try:
            return super().add_documents(documents, ids=ids, **kwargs)
        except Exception:
            self._logger.exception("vector add failed")
            raise

    async def aadd_documents(
        self, documents: list[Document], ids: list[str] | None = None, **kwargs: Any
    ) -> list[str]:
        self._logger.debug("vector add count={}", len(documents))
        try:
            return await super().aadd_documents(documents, ids=ids, **kwargs)
        except Exception:
            self._logger.exception("vector add failed")
            raise

    def _similarity_search_with_score_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        filter: Callable[[Document], bool] | None = None,
    ) -> list[tuple[Document, float, list[float]]]:
        self._logger.debug("vector search with score by vector k={}", k)
        try:
            docs = super()._similarity_search_with_score_by_vector(
                embedding, k=k, filter=filter
            )
        except Exception:
            self._logger.exception("vector search with score by vector failed")
            raise
        self._logger.debug("vector search with score by vector hits={}", len(docs))
        return docs

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        *,
        filter: Callable[[Document], bool] | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        self._logger.debug("vector max marginal relevance search by vector k={}", k)
        try:
            docs = super().max_marginal_relevance_search_by_vector(
                embedding,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=lambda_mult,
                filter=filter,
                **kwargs,
            )
        except Exception:
            self._logger.exception("vector max marginal relevance search failed")
            raise
        self._logger.debug("vector max marginal relevance search hits={}", len(docs))
        return docs

    def delete(self, ids: Sequence[str] | None = None, **kwargs: Any) -> None:
        self._logger.debug("vector delete count={}", len(ids) if ids is not None else 0)
        try:
            super().delete(ids=ids, **kwargs)
        except Exception:
            self._logger.exception("vector delete failed")
            raise

    async def aget_by_meta(self, filters: Mapping[str, list[str]]) -> list[Document]:
        self._logger.debug("vector get by meta filters={}", dict(filters))
        docs = [
            Document(
                id=item["id"],
                page_content=item["text"],
                metadata=dict(item["metadata"]),
            )
            for item in self.store.values()
            if all(
                item["metadata"].get(key) in values for key, values in filters.items()
            )
        ]
        self._logger.debug("vector get by meta hits={}", len(docs))
        return docs

    async def areplace_all(self, documents: list[Document]) -> list[str]:
        existing = list(self.store.keys())
        if existing:
            await self.adelete(existing)
        if not documents:
            return []
        return await self.aadd_documents(documents)
