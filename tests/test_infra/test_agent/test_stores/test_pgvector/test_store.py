from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.protocols import VectorStore
from heimdall.infrastructure.agent.stores import PGVectorStore
from langchain_core.documents import Document
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig
from tests.support import SilentLogger


@pytest.mark.asyncio
async def test_lc_pg_areplace_all_clears_then_adds() -> None:
    inner = MagicMock()
    inner.aadd_documents = AsyncMock(return_value=["id-1"])
    store = PGVectorStore(inner, HybridSearchConfig(), SilentLogger())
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
    store = PGVectorStore(inner, HybridSearchConfig(), SilentLogger())
    store.aclear = AsyncMock()  # type: ignore[method-assign]

    assert await store.areplace_all([]) == []
    store.aclear.assert_awaited_once_with()
    inner.aadd_documents.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filters", "where"),
    [
        ({}, None),
        ({"source": ["runbooks/a.md"]}, {"source": "runbooks/a.md"}),
        (
            {"source": ["runbooks/a.md", "runbooks/b.md"]},
            {"source": {"$in": ["runbooks/a.md", "runbooks/b.md"]}},
        ),
        (
            {"source": ["runbooks/a.md"], "h2": ["Checks"]},
            {"$and": [{"source": "runbooks/a.md"}, {"h2": "Checks"}]},
        ),
    ],
)
async def test_pg_aget_by_meta_builds_where(
    filters: dict[str, list[str]], where: dict[str, Any] | None
) -> None:
    inner = MagicMock()
    inner.aget = AsyncMock(return_value={"ids": [], "documents": [], "metadatas": []})
    store = PGVectorStore(inner, HybridSearchConfig(), SilentLogger())

    assert await store.aget_by_meta(filters) == []
    inner.aget.assert_awaited_once_with(where=where)


@pytest.mark.asyncio
async def test_pg_aget_by_meta_builds_documents() -> None:
    inner = MagicMock()
    inner.aget = AsyncMock(
        return_value={
            "ids": ["id-1", "id-2"],
            "documents": ["## Checks", "preamble"],
            "metadatas": [
                {"source": "runbooks/a.md", "h2": "Checks"},
                {"source": "runbooks/a.md"},
            ],
        }
    )
    store = PGVectorStore(inner, HybridSearchConfig(), SilentLogger())

    assert await store.aget_by_meta({"source": ["runbooks/a.md"]}) == [
        Document(
            id="id-1",
            page_content="## Checks",
            metadata={"source": "runbooks/a.md", "h2": "Checks"},
        ),
        Document(
            id="id-2",
            page_content="preamble",
            metadata={"source": "runbooks/a.md"},
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters", [{"source": []}, {"source": ["runbooks/a.md"], "h2": []}]
)
async def test_pg_aget_by_meta_empty_values_skip_the_query(
    filters: dict[str, list[str]],
) -> None:
    inner = MagicMock()
    inner.aget = AsyncMock()
    store = PGVectorStore(inner, HybridSearchConfig(), SilentLogger())

    assert await store.aget_by_meta(filters) == []
    inner.aget.assert_not_awaited()


def test_pg_store_implements_application_protocol() -> None:
    store = PGVectorStore(MagicMock(), HybridSearchConfig(), SilentLogger())
    assert isinstance(store, VectorStore)
