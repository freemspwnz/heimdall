import types
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Self

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig
from sqlalchemy import text

from heimdall.application.protocols import Logger

from .patch import fix_query_collection


class PGVectorStore(VectorStore):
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
        self._logger = logger.bind(module=self.__class__.__name__)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    async def aget_by_meta(self, filters: Mapping[str, list[str]]) -> list[Document]:
        self._logger.debug("vector get by meta filters={}", dict(filters))
        if any(not values for values in filters.values()):
            return []
        try:
            rows = await self._store.aget(where=self._where(filters))
        except Exception:
            self._logger.exception("vector get by meta failed")
            raise
        docs = [
            Document(id=doc_id, page_content=content, metadata=metadata)
            for doc_id, content, metadata in zip(
                rows["ids"], rows["documents"], rows["metadatas"], strict=True
            )
        ]
        self._logger.debug("vector get by meta hits={}", len(docs))
        return docs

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
        self, query: str, k: int = 4, **kwargs: Any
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
        self, query: str, k: int = 4, **kwargs: Any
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
    def _where(filters: Mapping[str, list[str]]) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = [
            {key: values[0] if len(values) == 1 else {"$in": list(values)}}
            for key, values in filters.items()
        ]
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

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
