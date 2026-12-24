from itertools import chain
from typing import Self, cast

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from heimdall.application.protocols import Logger, VectorStore

from .....constants import DEFAULT_QUESTION_KIND
from ...state import GraphState, StateUpdate
from ...utils import _runbook_name
from .prompts import build_classify_prompt
from .result import ClassifyResult

_WHEN_H2 = "Когда"


class classify:
    def __init__(
        self,
        chat: BaseChatModel,
        prompt: ChatPromptTemplate,
        store: VectorStore,
        logger: Logger,
    ) -> None:
        self._chat = chat
        self._prompt = prompt
        self._store = store
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        catalog = _catalog(await self._store.aget_by_meta({}))
        names = {name for name, _block in catalog}
        kind = DEFAULT_QUESTION_KIND
        runbooks: list[str] = []
        user = _user(state["question"], catalog)
        prompt = await self._prompt.ainvoke({"input": state["question"]})
        messages = prompt.to_messages()
        messages[-1] = HumanMessage(content=user)
        try:
            response = cast(
                ClassifyResult,
                await self._chat.with_structured_output(
                    ClassifyResult, method="json_schema"
                ).ainvoke(
                    messages,
                    config={"tags": ["classify"], "metadata": {"node": "classify"}},
                ),
            )
        except Exception:
            self._logger.exception("classify failed; defaulting to diagnose")
        else:
            kind = response.question_kind
            runbooks = _selected(response.runbooks, names)
        self._logger.info("question_kind={}", kind)
        return {"question_kind": kind, "runbooks": runbooks}

    @classmethod
    async def create(
        cls,
        chat: BaseChatModel,
        embeddings: Embeddings,
        store: VectorStore,
        logger: Logger,
    ) -> Self:
        prompt = await build_classify_prompt(embeddings)
        return cls(chat, prompt, store, logger)


def _catalog(documents: list[Document]) -> list[tuple[str, str]]:
    files: dict[str, list[Document]] = {}
    for doc in documents:
        name = _runbook_name(doc.metadata.get("source"))
        if name is not None:
            files.setdefault(name, []).append(doc)
    return [(name, _catalog_block(name, files[name])) for name in sorted(files)]


def _catalog_block(name: str, chunks: list[Document]) -> str:
    title = next((line for doc in chunks if (line := _title(doc))), None)
    # The store does not keep chunk order, so pick by content, not by position.
    # A chunk without a "## " line is a preamble or a tail of a long section.
    sections = [(doc, text) for doc in chunks if (text := _section(doc))]
    section = next(
        chain(
            (text for doc, text in sections if doc.metadata.get("h2") == _WHEN_H2),
            (text for doc, text in sections if _opens_with_h1(doc)),
            (text for _doc, text in sections),
        ),
        None,
    )
    return "\n".join(part for part in (name, title, section) if part)


def _title(doc: Document) -> str | None:
    raw = doc.metadata.get("h1")
    if isinstance(raw, str) and (title := raw.strip()):
        return f"# {title}"
    return None


def _opens_with_h1(doc: Document) -> bool:
    lines = doc.page_content.strip().splitlines()
    return bool(lines and lines[0].startswith("# "))


def _section(doc: Document) -> str:
    lines = [line.rstrip() for line in doc.page_content.splitlines()]
    for index, line in enumerate(lines):
        if line.startswith("## "):
            return "\n".join(lines[index:]).strip()
    return ""


def _user(question: str, catalog: list[tuple[str, str]]) -> str:
    body = "\n\n".join(block for _name, block in catalog)
    return f"Вопрос: {question}\n\nКаталог:\n\n{body}"


def _selected(raw: list[str], names: set[str]) -> list[str]:
    chosen: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if item not in names or item in seen:
            continue
        seen.add(item)
        chosen.append(item)
    return chosen
