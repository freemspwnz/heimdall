from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.application.protocols import Logger

from ..state import GraphState, StateUpdate


class retrieve:
    def __init__(
        self,
        retriever: BaseRetriever,
        logger: Logger,
    ) -> None:
        self._retriever = retriever
        self._logger = logger

    async def __call__(self, state: GraphState) -> StateUpdate:
        question = state["question"]
        self._logger.info("question {}", question.replace("\n", " "))
        loaded = self._read_runbooks(state.get("runbooks"))
        if loaded:
            return self._log_sources(self._logger, {"documents": loaded})
        return await self._search(state)

    async def _search(self, state: GraphState) -> StateUpdate:
        try:
            raw = await self._retriever.ainvoke(state["question"])
        except EmbeddingsUnavailable:
            raw = []
        documents = [
            Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            for doc in raw
        ]
        return self._log_sources(self._logger, {"documents": documents})

    @staticmethod
    def _read_runbooks(raw: object) -> list[Document]:
        from ...paths import RUNBOOKS_DIR

        if not isinstance(raw, list):
            return []
        loaded: list[Document] = []
        seen: set[str] = set()
        for item in raw:
            if (
                not isinstance(item, str)
                or not retrieve._bare_name(item)
                or item in seen
            ):
                continue
            seen.add(item)
            try:
                text = (RUNBOOKS_DIR / item).read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            loaded.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": f"runbooks/{item}",
                        "from_disk": True,
                    },
                )
            )
        return loaded

    @staticmethod
    def _log_sources(logger: Logger, update: StateUpdate) -> StateUpdate:
        docs = update.get("documents") or []
        names: list[str] = []
        seen: set[str] = set()
        if isinstance(docs, list):
            for doc in docs:
                if not isinstance(doc, Document):
                    continue
                source = doc.metadata.get("source")
                if isinstance(source, str) and source and source not in seen:
                    seen.add(source)
                    names.append(source)
        logger.info("sources={}", ",".join(names))
        return update

    @staticmethod
    def _bare_name(name: str) -> bool:
        return (
            bool(name)
            and name not in {".", ".."}
            and "/" not in name
            and "\\" not in name
        )
