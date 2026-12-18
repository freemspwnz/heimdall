from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from asyncpg.exceptions import DuplicateTableError
from langchain_core.embeddings import Embeddings
from langchain_postgres import Column, PGEngine
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    reciprocal_rank_fusion,
)
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import create_async_engine
from langchain_postgres import PGEngine

from heimdall.application.protocols import Logger

from ....constants import RETRIEVE_TOP_K
from .store import LCPGVectorStore


@asynccontextmanager
async def open_pgvectorstore(
    url: str, embedding: Embeddings, logger: Logger
) -> AsyncIterator[LCPGVectorStore]:

    engine = PGEngine.from_engine(create_async_engine(url))

    # Keep tsv_column="content_tsv". The table already has this NOT NULL
    # column and GIN index langchain_tsv_index. An empty string means
    # "no TSV column" to langchain-postgres, and create() does not write
    # the name back. Insert then skips content_tsv and fails on NOT NULL,
    # sparse search falls back to to_tsvector(content) without the GIN
    # index, and aapply_hybrid_search_index builds an expression index.
    config = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.simple",
        fusion_function=reciprocal_rank_fusion,
        fusion_function_parameters={"rrf_k": 60},
        primary_top_k=20,  # vector candidates
        secondary_top_k=20,  # FTS candidates
    )

    try:
        try:
            await engine.ainit_vectorstore_table(
                table_name="heimdall",
                vector_size=768,
                metadata_columns=[Column("source", "TEXT")],
                hybrid_search_config=config,
            )

        except ProgrammingError as e:
            cause = getattr(e.orig, "__cause__", None)
            if not isinstance(cause, DuplicateTableError):
                raise

        store = await AsyncPGVectorStore.create(
            engine=engine,
            embedding_service=embedding,
            table_name="heimdall",
            metadata_columns=["source"],
            k=RETRIEVE_TOP_K,
            hybrid_search_config=config,
        )

        try:
            await store.aapply_hybrid_search_index()
        except Exception:
            pass

        yield LCPGVectorStore(store=store, config=config, logger=logger)

    finally:
        await engine.close()
