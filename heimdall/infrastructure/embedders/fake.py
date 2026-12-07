from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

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


class FakeEmbedder(DeterministicFakeEmbedding):
    """Тестовый LC Embeddings; logger опционален."""

    def __init__(self, *, size: int = 16) -> None:
        super().__init__(size=size)


class RAGFakeEmbedder(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        t = text.lower()
        return [float(t.count(k)) for k in KEYWORDS]
