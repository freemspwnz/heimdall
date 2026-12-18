from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.infrastructure.agent.stores import LCPGVectorStore
from langchain_core.documents import Document
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig
from tests.support import SilentLogger


@pytest.mark.asyncio
async def test_lc_pg_areplace_all_clears_then_adds() -> None:
    inner = MagicMock()
    inner.aadd_documents = AsyncMock(return_value=["id-1"])
    store = LCPGVectorStore(inner, HybridSearchConfig(), SilentLogger())
    store.aclear = AsyncMock()  # type: ignore[method-assign]

    docs = [Document(page_content="tunnel", metadata={"source": "runbooks/t.md"})]
    ids = await store.areplace_all(docs)

    store.aclear.assert_awaited_once_with()
    inner.aadd_documents.assert_awaited_once_with(docs)
    assert ids == ["id-1"]


@pytest.mark.asyncio
async def test_lc_pg_areplace_all_empty_only_clears() -> None:
    inner = MagicMock()
    inner.aadd_documents = AsyncMock()
    store = LCPGVectorStore(inner, HybridSearchConfig(), SilentLogger())
    store.aclear = AsyncMock()  # type: ignore[method-assign]

    assert await store.areplace_all([]) == []
    store.aclear.assert_awaited_once_with()
    inner.aadd_documents.assert_not_awaited()
