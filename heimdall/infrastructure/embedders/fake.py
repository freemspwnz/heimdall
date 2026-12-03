from langchain_core.embeddings import DeterministicFakeEmbedding

KEYWORDS = [
    "postgres",
    "exporter",
    "traefik",
    "whoami",
    "3x-ui",
    "tunnel",
    "loki",
    "jellyfin",
    "restart",
]


class FakeEmbedder:
    def __init__(self, *, size: int = 16) -> None:
        self._inner = DeterministicFakeEmbedding(size=size)

    async def embed(
        self,
        texts: list[str],
        *,
        query: bool = False,
    ) -> list[list[float]]:
        if not texts:
            return []
        if query and len(texts) == 1:
            return [await self._inner.aembed_query(texts[0])]
        if query:
            return [await self._inner.aembed_query(t) for t in texts]
        return await self._inner.aembed_documents(texts)


class RAGFakeEmbedder:
    async def embed(
        self,
        texts: list[str],
        *,
        query: bool = False,
    ) -> list[list[float]]:
        del query
        out: list[list[float]] = []
        for text in texts:
            t = text.lower()
            out.append([float(t.count(k)) for k in KEYWORDS])
        return out
