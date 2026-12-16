from typing import Protocol

from langchain_core.documents import Document


class Splitter(Protocol):
    def split_text(self, text: str) -> list[Document]:
        ...