from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolCall
from langchain_core.tools import BaseToolkit

from heimdall.application.protocols import Logger

from ....constants import CHECKS_H2
from ..state import GraphState, StateUpdate
from ..utils import _runbook_source


class preflight:
    def __init__(self, toolkit: BaseToolkit, logger: Logger) -> None:
        self._allowed_tools: frozenset[str] = frozenset(
            t.name for t in toolkit.get_tools()
        )
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        documents = list(state.get("documents") or [])
        if not self._only_selected(documents, state.get("runbooks") or []):
            return {"documents": documents}

        docs_out: list[Document] = []
        planned: list[ToolCall] = []
        for doc in documents:
            if doc.metadata.get("h2") != CHECKS_H2:
                docs_out.append(doc)
                continue
            source = doc.metadata.get("source")
            for line in self._check_lines(doc.page_content):
                parsed = self._parse_call_line(line)
                if parsed is None:
                    self._logger.warning(
                        "bad preflight line source={}: {}",
                        source,
                        line,
                    )
                    continue
                name, arguments = parsed
                if name not in self._allowed_tools:
                    self._logger.warning(
                        "unknown preflight tool source={}: {}",
                        source,
                        name,
                    )
                    continue
                planned.append(
                    {
                        "name": name,
                        "args": dict(arguments),
                        "id": f"preflight-{len(planned) + 1}",
                        "type": "tool_call",
                    }
                )

        update: StateUpdate = {"documents": docs_out}
        if planned:
            names = ",".join(str(call["name"]) for call in planned)
            self._logger.info(
                "preflight planned count={} tools={}",
                len(planned),
                names,
            )
            update["messages"] = [self._preflight_ai(planned)]
        return update

    @staticmethod
    def _only_selected(documents: list[Document], runbooks: list[str]) -> bool:
        """Search hits from other files must not trigger someone's checklist."""
        selected = {_runbook_source(name) for name in runbooks}
        return bool(documents) and all(
            doc.metadata.get("source") in selected for doc in documents
        )

    @staticmethod
    def _preflight_ai(calls: list[ToolCall]) -> AIMessage:
        return AIMessage(content="", tool_calls=calls)

    @staticmethod
    def _check_lines(text: str) -> list[str]:
        lines = (line.strip() for line in text.splitlines())
        return [line for line in lines if line and not line.startswith("#")]

    @staticmethod
    def _parse_call_line(line: str) -> tuple[str, dict[str, str]] | None:
        text = line.strip()
        if not text:
            return None

        index = 0
        while index < len(text) and not text[index].isspace():
            index += 1
        name = text[:index]
        if "=" in name or not name.isidentifier():
            return None

        arguments: dict[str, str] = {}
        while index < len(text):
            while index < len(text) and text[index].isspace():
                index += 1
            if index == len(text):
                break

            key_start = index
            while (
                index < len(text) and not text[index].isspace() and text[index] != "="
            ):
                index += 1
            key = text[key_start:index]
            if not key or index == len(text) or text[index] != "=":
                return None
            if key in arguments:
                return None
            index += 1
            if index == len(text):
                return None

            if text[index] == '"':
                index += 1
                value_start = index
                while index < len(text) and text[index] != '"':
                    index += 1
                if index == len(text):
                    return None
                value = text[value_start:index]
                index += 1
                if index < len(text) and not text[index].isspace():
                    return None
            else:
                value_start = index
                while index < len(text) and not text[index].isspace():
                    index += 1
                value = text[value_start:index]
                if not value:
                    return None
            arguments[key] = value

        return name, arguments
