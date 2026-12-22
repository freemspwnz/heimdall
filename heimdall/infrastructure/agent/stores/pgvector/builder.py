from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from asyncpg.exceptions import DuplicateTableError
from langchain_core.embeddings import Embeddings
from langchain_postgres import Column, PGEngine
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    reciprocal_rank_fusion,
)
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import create_async_engine

from heimdall.application.protocols import Logger

from .indexes import build_index
from .store import PGVectorStore


@asynccontextmanager
async def open_pgvectorstore(
    url: str, embeddings: Embeddings, logger: Logger
) -> AsyncIterator[PGVectorStore]:

    # Keep tsv_column="content_tsv". The table already has this NOT NULL
    # column and GIN index langchain_tsv_index. An empty string means
    # "no TSV column" to langchain-postgres, and create() does not write
    # the name back. Insert then skips content_tsv and fails on NOT NULL,
    # sparse search falls back to to_tsvector(content) without the GIN
    # index, and aapply_hybrid_search_index builds an expression index.
    hs_config = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.simple",
        fusion_function=reciprocal_rank_fusion,
        fusion_function_parameters={"rrf_k": 60},
        primary_top_k=20,  # vector candidates
        secondary_top_k=20,  # FTS candidates
    )
    idx, query_ops = build_index("hnsw")

    probe = await embeddings.aembed_query("test")
    vector_size = len(probe)
    if vector_size == 0:
        raise ValueError("Embeddings returned an empty vector")

    sqla_engine = create_async_engine(url)
    lc_engine = PGEngine.from_engine(sqla_engine)

    try:
        await _if_not_exists(
            lc_engine.ainit_vectorstore_table,
            table_name="heimdall",
            vector_size=vector_size,
            metadata_columns=[Column("source", "TEXT")],
            hybrid_search_config=hs_config,
        )

        async with sqla_engine.connect() as conn:
            result = await conn.execute(
                text(
                    """
                    SELECT format_type(a.atttypid, a.atttypmod)
                    FROM pg_attribute AS a
                    JOIN pg_class AS c ON c.oid = a.attrelid
                    JOIN pg_namespace AS n ON n.oid = c.relnamespace
                    WHERE n.nspname = 'public'
                    AND c.relname = 'heimdall'
                    AND a.attname = 'embedding'
                    AND a.attnum > 0
                    AND NOT a.attisdropped
                    """
                )
            )
            typ = result.scalar_one_or_none()

        if typ != f"vector({vector_size})":
            raise ValueError(f"Database vector size mismatch: {typ} != {vector_size}")

        store = await AsyncPGVectorStore.create(
            engine=lc_engine,
            embedding_service=embeddings,
            table_name="heimdall",
            metadata_columns=["source"],
            index_query_options=query_ops,
            hybrid_search_config=hs_config,
        )

        await _if_not_exists(store.aapply_hybrid_search_index)

        if not await store.is_valid_index(idx.name):
            await _if_not_exists(store.aapply_vector_index, index=idx)

        yield PGVectorStore(store=store, config=hs_config, logger=logger)

    finally:
        await lc_engine.close()


async def _if_not_exists[T](
    foo: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any
) -> T | None:
    try:
        return await foo(*args, **kwargs)
    except ProgrammingError as e:
        cause = getattr(e.orig, "__cause__", None)
        if not isinstance(cause, DuplicateTableError):
            raise
    return None
