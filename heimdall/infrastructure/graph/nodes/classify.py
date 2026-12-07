from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from heimdall.application.protocols import ChatModel, Logger
from heimdall.infrastructure.constants import DEFAULT_QUESTION_KIND

from ..prompts import CLASSIFY_SYSTEM
from ..state import GraphState, StateUpdate


class ClassifyResult(BaseModel):
    question_kind: Literal["meta", "status", "diagnose", "action"] = Field(
        description=(
            "meta — возможности агента, инвентарь, «что видишь», без починки; "
            "status — текущее состояние сервиса или хоста; "
            "diagnose — почему сломано / что не так / разбор причины; "
            "action — просьба что-то сделать (например рестарт)"
        )
    )
    runbooks: list[str] = Field(
        default_factory=list,
        description=(
            "Имена файлов из каталога, скопированные символ в символ; "
            "пустой список, если вопрос ни про один файл; несколько имён допустимы"
        ),
    )


class classify:
    def __init__(self, chat: ChatModel, logger: Logger) -> None:
        self._chat = chat
        self._logger = logger

    async def __call__(self, state: GraphState) -> StateUpdate:
        catalog = _catalog()
        names = {name for name, _block in catalog}
        kind = DEFAULT_QUESTION_KIND
        runbooks: list[str] = []
        try:
            response: ClassifyResult = await self._chat.with_structured_output(
                ClassifyResult, method="json_schema"
            ).ainvoke(
                [
                    SystemMessage(content=CLASSIFY_SYSTEM),
                    HumanMessage(content=_user(state["question"], catalog)),
                ],
                config={"tags": ["classify"], "metadata": {"node": "classify"}},
            )
        except Exception:
            self._logger.exception("classify failed; defaulting to diagnose")
        else:
            kind = response.question_kind
            runbooks = _selected(response.runbooks, names)
        self._logger.info("question_kind={}", kind)
        return {"question_kind": kind, "runbooks": runbooks}


def _catalog() -> list[tuple[str, str]]:
    from ..paths import RUNBOOKS_DIR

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
