import pytest

from evals.rag.runner import RagEvalsRunner


@pytest.mark.live
@pytest.mark.asyncio
async def test_rag_evals() -> None:
    """Hybrid retrieval with HNSW, local embedder, local reranker + Postgres
    (not in default CI).
    """
    await RagEvalsRunner().run()
