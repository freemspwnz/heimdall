from typing import Any, ClassVar

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    TextSplitter,
)

from heimdall.application.protocols import Logger

from ...constants import CHECKS_H2


class MarkdownSplitter(TextSplitter):
    _CHUNK_SIZE = 800
    _CHUNK_OVERLAP = 100
    _HEADERS: ClassVar[list[tuple[str, str]]] = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]

    def __init__(self, logger: Logger) -> None:
        super().__init__(
            chunk_size=self._CHUNK_SIZE,
            chunk_overlap=self._CHUNK_OVERLAP,
        )
        self._headers = MarkdownHeaderTextSplitter(
            headers_to_split_on=self._HEADERS,
            strip_headers=False,
        )
        self._recursive = RecursiveCharacterTextSplitter(
            chunk_size=self._CHUNK_SIZE,
            chunk_overlap=self._CHUNK_OVERLAP,
        )
        self._logger = logger.bind(module=self.__class__.__name__)

    def split_text(self, text: str) -> list[str]:
        return [chunk.page_content for chunk in self._split(text)]

    def create_documents(
        self,
        texts: list[str],
        metadatas: list[dict[Any, Any]] | None = None,
    ) -> list[Document]:
        file_metadatas = metadatas or [{} for _ in texts]
        return [
            Document(
                page_content=chunk.page_content,
                metadata={**chunk.metadata, **file_metadata},
            )
            for text, file_metadata in zip(texts, file_metadatas, strict=True)
            for chunk in self._split(text)
        ]

    def _split(self, text: str) -> list[Document]:
        header_docs = self._headers.split_text(text)
        chunks: list[Document] = []
        for doc in header_docs:
            # preflight runs Checks line by line: a cut or an overlap would
            # break a call or run it twice.
            if (
                doc.metadata.get("h2") == CHECKS_H2
                or len(doc.page_content) <= self._CHUNK_SIZE
            ):
                chunks.append(doc)
            else:
                chunks.extend(self._recursive.split_documents([doc]))
        chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
        self._logger.debug(
            "split header_docs={} chunks={}",
            len(header_docs),
            len(chunks),
        )
        return chunks
