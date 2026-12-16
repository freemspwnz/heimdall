from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Self

from asyncpg.exceptions import DuplicateTableError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_postgres import Column, PGEngine, PGVectorStore
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from heimdall.application.protocols import Logger

from ...constants import RETRIEVE_TOP_K


class LCPGVectorStore(VectorStore):
    def __init__(self, store: PGVectorStore, logger: Logger) -> None:
        self._store = store
        self._logger = logger

    async def aadd_documents(
        self, documents: list[Document], **kwargs: Any
    ) -> list[str]:
        self._logger.debug("vector add count={}", len(documents))
        try:
            return await self._store.aadd_documents(documents, **kwargs)
        except Exception:
            self._logger.exception("vector add failed")
            raise

    async def asimilarity_search(
        self, query: str, k: int = RETRIEVE_TOP_K, **kwargs: Any
    ) -> list[Document]:
        self._logger.debug("vector search k={}", k)
        try:
            return await self._store.asimilarity_search(query, k=k, **kwargs)
        except Exception:
            self._logger.exception("vector search failed")
            raise

    async def adelete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        self._logger.debug("vector delete count={}", len(ids) if ids is not None else 0)
        try:
            return await self._store.adelete(ids=ids, **kwargs)
        except Exception:
            self._logger.exception("vector delete failed")
            raise

    def similarity_search(
        self, query: str, k: int = RETRIEVE_TOP_K, **kwargs: Any
    ) -> list[Document]:
        self._logger.debug("vector search k={}", k)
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
        raise NotImplementedError("use async with open_pgvectorstore(...)")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    async def areplace_all(self, documents: list[Document]) -> list[str]:
        await self.aclear()
        if not documents:
            return []
        return await self.aadd_documents(documents)

    async def aclear(self) -> None:
        engine = self._store._engine

        async def _delete() -> None:
            async with engine._pool.connect() as conn:
                await conn.execute(text("DELETE FROM heimdall"))
                await conn.commit()

        await engine._run_as_async(_delete())


@asynccontextmanager
async def open_pgvectorstore(
    url: str, embedding: Embeddings, logger: Logger
) -> AsyncIterator[LCPGVectorStore]:

    engine = PGEngine.from_connection_string(url)

    try:
        try:
            await engine.ainit_vectorstore_table(
                table_name="heimdall",
                vector_size=768,
                metadata_columns=[Column("source", "TEXT")],
            )

        except ProgrammingError as e:
            cause = getattr(e.orig, "__cause__", None)
            if not isinstance(cause, DuplicateTableError):
                raise

        store = await PGVectorStore.create(
            engine=engine,
            embedding_service=embedding,
            table_name="heimdall",
            metadata_columns=["source"],
            k=RETRIEVE_TOP_K,
        )
        yield LCPGVectorStore(store=store, logger=logger)

    finally:
        await engine.close()
