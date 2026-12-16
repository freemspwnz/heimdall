from typing import ClassVar

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from heimdall.application.protocols import Logger


class MarkdownSplitter:
    _CHUNK_SIZE = 800
    _CHUNK_OVERLAP = 100
    _HEADERS: ClassVar[list[tuple[str, str]]] = [("##", "h2"), ("###", "h3")]

    def __init__(self, logger: Logger) -> None:
        self._headers = MarkdownHeaderTextSplitter(
            headers_to_split_on=self._HEADERS,
            strip_headers=False,
        )
        self._recursive = RecursiveCharacterTextSplitter(
            chunk_size=self._CHUNK_SIZE,
            chunk_overlap=self._CHUNK_OVERLAP,
        )
        self._logger = logger.bind(module=self.__class__.__name__)

    def split_text(self, text: str) -> list[Document]:
        header_docs = self._headers.split_text(text)
        chunks: list[Document] = []
        for doc in header_docs:
            if len(doc.page_content) > self._CHUNK_SIZE:
                chunks.extend(self._recursive.split_documents([doc]))
            else:
                chunks.append(doc)
        chunks = [d for d in chunks if d.page_content.strip()]
        self._logger.debug(
            "split header_docs={} chunks={}",
            len(header_docs),
            len(chunks),
        )
        return chunks
