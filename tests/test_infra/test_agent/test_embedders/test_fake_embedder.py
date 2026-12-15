import pytest
from heimdall.infrastructure.agent.embedders import RAGFakeEmbedder


@pytest.mark.asyncio
async def test_fake_embedder_keyword_bag_of_words() -> None:
    embedder = RAGFakeEmbedder()
    vectors = await embedder.aembed_documents(["Restart postgres now", "jellyfin"])
    assert vectors[0][0] == 1.0  # postgres
    assert vectors[0][8] == 1.0  # restart
    assert vectors[1][7] == 1.0  # jellyfin
    assert vectors[1][0] == 0.0
