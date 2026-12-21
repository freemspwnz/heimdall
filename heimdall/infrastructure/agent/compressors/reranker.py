from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import Callbacks
from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import ConfigDict, Field

from heimdall.application.protocols import Logger


class CrossEncoderReranker(BaseDocumentCompressor):
    encoder: BaseCrossEncoder
    logger: Logger
    top_n: int = Field(default=5, ge=1)

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    def model_post_init(self, context: Any, /) -> None:
        self._logger = self.logger.bind(module=self.__class__.__name__)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        if not documents:
            return []
        self._logger.debug("rerank candidates={}", len(documents))
        scores = self.encoder.score([(query, doc.page_content) for doc in documents])
        ranked = [
            doc
            for doc, _ in sorted(
                zip(documents, scores, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
        ]
        result = ranked[: self.top_n]
        self._logger.debug("rerank kept={}", len(result))
        return result
