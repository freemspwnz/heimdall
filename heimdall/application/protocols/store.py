from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from langchain_core.documents import Document


@runtime_checkable
class VectorStore(Protocol):
    async def areplace_all(self, documents: list[Document]) -> list[str]: ...

    async def aget_by_meta(self, filters: Mapping[str, list[str]]) -> list[Document]:
        """Lookup documents by metadata filters.

        - {}: all documents
        - {"source": ["runbooks/postgres.md", "runbooks/redis.md"]}
        - keys are AND, values are OR
        - an empty list of values matches nothing
        """
        ...
