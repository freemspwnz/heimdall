from typing import Any
from unittest.mock import MagicMock

import pytest
from heimdall.infrastructure.agent.stores.pgvector.patch import fix_query_collection
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig
from langchain_postgres.v2.indexes import HNSWQueryOptions


class _FakeResult:
    def mappings(self) -> "_FakeResult":
        return self

    def fetchall(self) -> list[Any]:
        return []


class _FakeBegin:
    def __init__(self, conn: "_FakeConn") -> None:
        self._conn = conn

    async def __aenter__(self) -> "_FakeConn":
        self._conn.in_transaction = True
        self._conn.begin_calls += 1
        return self._conn

    async def __aexit__(self, *args: object) -> None:
        self._conn.in_transaction = False


class _FakeConn:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.statements: list[tuple[str, bool]] = []
        self.in_transaction = False
        self.begin_calls = 0

    async def __aenter__(self) -> "_FakeConn":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def begin(self) -> _FakeBegin:
        return _FakeBegin(self)

    async def execute(self, *args: object, **kwargs: object) -> _FakeResult:
        statement = str(args[0]) if args else ""
        self.statements.append((statement, self.in_transaction))
        if len(args) > 1 and isinstance(args[1], dict):
            self.calls.append(args[1])
        return _FakeResult()


def _store(config: HybridSearchConfig) -> tuple[MagicMock, _FakeConn]:
    conn = _FakeConn()
    store = MagicMock()
    store.k = 4
    store.hybrid_search_config = config
    store.distance_strategy.operator = "<=>"
    store.distance_strategy.search_function = "cosine_distance"
    store.id_column = "langchain_id"
    store.content_column = "content"
    store.embedding_column = "embedding"
    store.metadata_columns = ["source"]
    store.metadata_json_column = "langchain_metadata"
    store.schema_name = "public"
    store.table_name = "heimdall"
    store.embedding_service = object()
    store.index_query_options = None
    store.engine.connect.return_value = conn
    return store, conn


@pytest.mark.asyncio
async def test_fix_query_collection_keeps_fusion_params_unchanged() -> None:
    captured: dict[str, Any] = {}

    def fusion(primary: list[Any], secondary: list[Any], **kwargs: Any) -> list[Any]:
        captured.update(kwargs)
        return []

    params = {"rrf_k": 60}
    config = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.simple",
        fts_query="fatal or clients",
        fusion_function=fusion,
        fusion_function_parameters=params,
        primary_top_k=20,
        secondary_top_k=20,
    )

    store, _conn = _store(config)
    await fix_query_collection(
        store,
        [0.1, 0.2],
        k=5,
        hybrid_search_config=config,
    )

    assert params == {"rrf_k": 60}
    assert captured["fetch_top_k"] == 5
    assert captured["rrf_k"] == 60


@pytest.mark.asyncio
async def test_fix_query_collection_binds_secondary_top_k() -> None:
    def fusion(primary: list[Any], secondary: list[Any], **kwargs: Any) -> list[Any]:
        return []

    config = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.simple",
        fts_query="fatal or clients",
        fusion_function=fusion,
        fusion_function_parameters={"rrf_k": 60},
        primary_top_k=20,
        secondary_top_k=17,
    )
    store, conn = _store(config)

    await fix_query_collection(
        store,
        [0.1, 0.2],
        k=5,
        hybrid_search_config=config,
    )

    sparse_params = next(call for call in conn.calls if "fts_query" in call)
    assert sparse_params["secondary_top_k"] == 17


@pytest.mark.asyncio
async def test_fix_query_collection_sets_index_options_inside_transaction() -> None:
    def fusion(primary: list[Any], secondary: list[Any], **kwargs: Any) -> list[Any]:
        return []

    config = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.simple",
        fusion_function=fusion,
        fusion_function_parameters={"rrf_k": 60},
        primary_top_k=20,
        secondary_top_k=20,
    )
    store, conn = _store(config)
    store.index_query_options = HNSWQueryOptions(ef_search=80)

    await fix_query_collection(
        store,
        [0.1, 0.2],
        k=5,
        hybrid_search_config=config,
    )

    set_local = [
        in_txn
        for statement, in_txn in conn.statements
        if statement.startswith("SET LOCAL hnsw.ef_search = 80")
    ]
    dense_select = [
        in_txn
        for statement, in_txn in conn.statements
        if "LIMIT :dense_limit" in statement
    ]
    assert conn.begin_calls == 1
    assert set_local == [True]
    assert dense_select == [True]
