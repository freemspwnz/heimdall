from typing import Any, Self

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_postgres import Column, PGEngine, PGVectorStore

from heimdall.application.protocols import Logger

from ...constants import RETRIEVE_TOP_K


class LCPGVectorStore(VectorStore):
    def __init__(self, store: PGVectorStore, logger: Logger) -> None:
        self._store = store
        self._logger = logger

    async def aadd_documents(
        self, documents: list[Document], **kwargs: Any
    ) -> list[str]:
        self._logger.info("vector add count={}", len(documents))
        try:
            return await self._store.aadd_documents(documents, **kwargs)
        except Exception:
            self._logger.exception("vector add failed")
            raise

    async def asimilarity_search(
        self, query: str, k: int = RETRIEVE_TOP_K, **kwargs: Any
    ) -> list[Document]:
        self._logger.info("vector search k={}", k)
        try:
            return await self._store.asimilarity_search(query, k=k, **kwargs)
        except Exception:
            self._logger.exception("vector search failed")
            raise

    async def adelete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        self._logger.info("vector delete count={}", len(ids) if ids is not None else 0)
        try:
            return await self._store.adelete(ids=ids, **kwargs)
        except Exception:
            self._logger.exception("vector delete failed")
            raise

    def similarity_search(
        self, query: str, k: int = RETRIEVE_TOP_K, **kwargs: Any
    ) -> list[Document]:
        self._logger.info("vector search k={}", k)
        try:
            return self._store.similarity_search(query, k=k, **kwargs)
        except Exception:
            self._logger.exception("vector search failed")
            raise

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
        raise NotImplementedError("use async build_pgvectorstore(...)")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


async def build_pgvectorstore(
    url: str, embedding: Embeddings, logger: Logger
) -> LCPGVectorStore:

    engine = PGEngine.from_connection_string(url)

    await engine.ainit_vectorstore_table(
        table_name="heimdall",
        vector_size=768,
        metadata_columns=[Column("source", "TEXT")],
    )

    store = await PGVectorStore.create(
        engine=engine,
        embedding_service=embedding,
        table_name="heimdall",
        metadata_columns=["source"],
        k=RETRIEVE_TOP_K,
    )
    return LCPGVectorStore(store=store, logger=logger)
