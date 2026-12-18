import types
from dataclasses import replace
from typing import Any, Self

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig
from sqlalchemy import text

from heimdall.application.protocols import Logger

from ....constants import RETRIEVE_TOP_K
from .patch import fix_query_collection


class LCPGVectorStore(VectorStore):
    def __init__(
        self, store: AsyncPGVectorStore, config: HybridSearchConfig, logger: Logger
    ) -> None:
        self._store = store
        setattr(  # noqa: B010
            self._store,
            "_AsyncPGVectorStore__query_collection",
            types.MethodType(fix_query_collection, self._store),
        )
        self._config = config
        self._logger = logger

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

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
        kwargs["hybrid_search_config"] = replace(
            self._config, fts_query=self._fts_keywords(query)
        )
        try:
            return await self._store.asimilarity_search(query, k=k, **kwargs)
        except Exception:
            self._logger.exception("vector search failed")
            raise

    def similarity_search(
        self, query: str, k: int = RETRIEVE_TOP_K, **kwargs: Any
    ) -> list[Document]:
        return self._store.similarity_search(query, k=k, **kwargs)

    async def adelete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        self._logger.debug("vector delete count={}", len(ids) if ids is not None else 0)
        try:
            return await self._store.adelete(ids=ids, **kwargs)
        except Exception:
            self._logger.exception("vector delete failed")
            raise

    async def areplace_all(self, documents: list[Document]) -> list[str]:
        await self.aclear()
        if not documents:
            return []
        return await self.aadd_documents(documents)

    async def aclear(self) -> None:
        async with self._store.engine.connect() as conn:
            await conn.execute(text("DELETE FROM heimdall"))
            await conn.commit()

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

    @staticmethod
    def _fts_keywords(question: str) -> str:
        tokens: list[str] = []
        for raw in question.split():
            token = raw.strip(".,!?;:\"'()[]{}«»")
            token = token.lstrip("-")
            if not token or token.lower() == "or":
                continue
            tokens.append(token.replace('"', ""))
        return " or ".join(f'"{token}"' for token in tokens)
