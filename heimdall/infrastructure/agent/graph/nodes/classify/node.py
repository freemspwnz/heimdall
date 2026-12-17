from typing import Self, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from heimdall.application.protocols import Logger

from .....constants import DEFAULT_QUESTION_KIND
from ...state import GraphState, StateUpdate
from .prompts import build_classify_prompt
from .result import ClassifyResult


class classify:
    def __init__(
        self, chat: BaseChatModel, prompt: ChatPromptTemplate, logger: Logger
    ) -> None:
        self._chat = chat
        self._prompt = prompt
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        catalog = _catalog()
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
        cls, chat: BaseChatModel, embeddings: Embeddings, logger: Logger
    ) -> Self:
        prompt = await build_classify_prompt(embeddings)
        return cls(chat, prompt, logger)


def _catalog() -> list[tuple[str, str]]:
    from ....paths import RUNBOOKS_DIR

    directory = RUNBOOKS_DIR
    try:
        candidates = sorted(
            (path for path in directory.glob("*.md") if path.is_file()),
            key=lambda path: path.name,
        )
    except OSError:
        return []
    entries: list[tuple[str, str]] = []
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        entries.append((path.name, _catalog_block(path.name, text)))
    return entries


def _catalog_block(name: str, text: str) -> str:
    title: str | None = None
    section: list[str] | None = None
    for line in text.splitlines():
        if title is None and line.startswith("# "):
            title = line
            continue
        if line.startswith("## "):
            if section is None:
                section = [line]
                continue
            break
        if section is not None:
            section.append(line)
    lines = [name]
    if title is not None:
        lines.append(title)
    if section is not None:
        lines.append("\n".join(section).strip())
    return "\n".join(lines)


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
