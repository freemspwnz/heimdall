from typing import Protocol

from langchain_core.documents import Document


class VectorStore(Protocol):
    async def areplace_all(self, documents: list[Document]) -> list[str]: ...
