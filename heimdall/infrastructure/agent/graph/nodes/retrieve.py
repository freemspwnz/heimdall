from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from heimdall.application.exceptions import (
    CrossEncoderUnavailable,
    EmbeddingsUnavailable,
)
from heimdall.application.protocols import Logger, VectorStore

from ..state import GraphState, StateUpdate
from ..utils import _runbook_source


class retrieve:
    def __init__(
        self, retriever: BaseRetriever, store: VectorStore, logger: Logger
    ) -> None:
        self._retriever = retriever
        self._store = store
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        question = state["question"]
        self._logger.debug("question {}", question.replace("\n", " "))
        loaded = await self._load_runbooks(state.get("runbooks"))
        if loaded:
            return self._log_sources(self._logger, {"documents": loaded})
        return await self._search(state)

    async def _search(self, state: GraphState) -> StateUpdate:
        try:
            documents = await self._retriever.ainvoke(state["question"])
        except (EmbeddingsUnavailable, CrossEncoderUnavailable):
            documents = []
        return self._log_sources(self._logger, {"documents": documents})

    async def _load_runbooks(self, raw: object) -> list[Document]:
        if not isinstance(raw, list):
            return []
        sources = [
            _runbook_source(name)
            for name in dict.fromkeys(item for item in raw if isinstance(item, str))
            if self._bare_name(name)
        ]
        # aget_by_meta({}) would return the whole store.
        if not sources:
            return []
        return await self._store.aget_by_meta({"source": sources})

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
