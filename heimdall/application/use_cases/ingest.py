from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document

from heimdall.application.protocols import Logger, Splitter, VectorStore

from ..exceptions import KnowledgeUnavailable


class Ingest:
    _INVENTORY = "inventory.md"
    _RUNBOOKS_GLOB = "*.md"

    def __init__(
        self,
        knowledge_dir: Path,
        store: VectorStore,
        splitter: Splitter,
        logger: Logger,
    ) -> None:
        self._knowledge_dir = knowledge_dir
        self._store = store
        self._splitter = splitter
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self) -> int:
        docs = self._load_docs()
        await self._store.areplace_all(docs)
        return len(docs)

    def _load_docs(self) -> list[Document]:
        if not self._knowledge_dir.is_dir():
            raise KnowledgeUnavailable(
                f"knowledge directory not found: {self._knowledge_dir}"
            )
        docs: list[Document] = []
        inventory = self._knowledge_dir / self._INVENTORY
        if inventory.is_file():
            docs.extend(self._docs_from(inventory))
        runbooks_dir = self._knowledge_dir / "runbooks"
        if runbooks_dir.is_dir():
            for path in sorted(runbooks_dir.glob(self._RUNBOOKS_GLOB)):
                docs.extend(self._docs_from(path))
        if not docs:
            raise KnowledgeUnavailable(
                f"knowledge directory is empty: {self._knowledge_dir}"
            )
        return docs

    def _docs_from(self, path: Path) -> list[Document]:
        source = path.relative_to(self._knowledge_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        split_docs = self._splitter.split_text(text)
        out: list[Document] = []
        for doc in split_docs:
            out.append(
                Document(
                    id=str(uuid4()),
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "source": source},
                )
            )
        self._logger.info("ingest source={} chunks={}", source, len(out))
        return out
