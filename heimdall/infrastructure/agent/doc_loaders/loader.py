from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from heimdall.application.protocols import Logger


class DocumentLoader(BaseLoader):
    def __init__(self, logger: Logger) -> None:
        self._logger = logger.bind(module=self.__class__.__name__)

    def load(self) -> list[Document]:
        self._logger.debug("load documents")
        return []
