from typing import Any, Protocol

from langchain_core.documents import Document


class Splitter(Protocol):
    def create_documents(
        self,
        texts: list[str],
        metadatas: list[dict[Any, Any]] | None = None,
    ) -> list[Document]: ...
