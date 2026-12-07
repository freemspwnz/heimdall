from typing import Protocol

from langchain_core.embeddings import Embeddings

from heimdall.domain.models import Chunk


class VectorStore(Protocol):
    async def upsert(self, chunks: list[Chunk], embedder: Embeddings) -> None: ...

    async def list_chunks(self) -> list[Chunk]: ...

    async def search(
        self,
        query: str,
        embedder: Embeddings,
        k: int = 5,
    ) -> list[Chunk]: ...
