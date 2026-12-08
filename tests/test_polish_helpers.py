from unittest.mock import AsyncMock, MagicMock, patch

import asyncpg
import pytest
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.stores import PgVectorStore


@pytest.mark.asyncio
async def test_pg_empty_upsert_deletes_existing_rows() -> None:
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.close = AsyncMock()
    conn.transaction = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=None),
            __aexit__=AsyncMock(return_value=None),
        )
    )

    with patch(
        "heimdall.infrastructure.agent.stores.pgvector.asyncpg.connect",
        AsyncMock(return_value=conn),
    ):
        store = PgVectorStore("postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall")
        await store.upsert([], FakeEmbedder())

    conn.execute.assert_awaited()
    sql = conn.execute.await_args.args[0]
    assert "DELETE FROM chunks" in sql
    conn.close.assert_awaited()


@pytest.mark.asyncio
async def test_pg_empty_upsert_ignores_missing_table() -> None:
    conn = MagicMock()

    async def execute(sql: str, *args: object) -> None:
        if "DELETE FROM chunks" in sql:
            raise asyncpg.UndefinedTableError("chunks")

    conn.execute = AsyncMock(side_effect=execute)
    conn.close = AsyncMock()

    with patch(
        "heimdall.infrastructure.agent.stores.pgvector.asyncpg.connect",
        AsyncMock(return_value=conn),
    ):
        store = PgVectorStore("postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall")
        await store.upsert([], FakeEmbedder())

    conn.close.assert_awaited()
