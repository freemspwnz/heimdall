import pytest

from evals.rag.runner import RagEvalsRunner


@pytest.mark.live
@pytest.mark.asyncio
async def test_rag_evals() -> None:
    """Hybrid retrieval with HNSW on local embedder + Postgres (not in default CI)."""
    await RagEvalsRunner().run()
