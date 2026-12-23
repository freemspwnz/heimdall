from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolCall
from langchain_core.tools import BaseToolkit

from heimdall.application.protocols import Logger

from ..state import GraphState, StateUpdate


class preflight:
    def __init__(self, toolkit: BaseToolkit, logger: Logger) -> None:
        self._allowed_tools: frozenset[str] = frozenset(
            t.name for t in toolkit.get_tools()
        )
        self._logger = logger.bind(module=self.__class__.__name__)

    async def __call__(self, state: GraphState) -> StateUpdate:
        docs_out: list[Document] = []
        planned: list[ToolCall] = []

        for doc in state.get("documents") or []:
            if not isinstance(doc, Document):
                continue
            if doc.metadata.get("from_disk") is not True:
                docs_out.append(doc)
                continue

            stripped, body_lines = self._scan_checks(doc.page_content)
            docs_out.append(
                Document(page_content=stripped, metadata=dict(doc.metadata))
            )
            source = doc.metadata.get("source")

            for line in body_lines:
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
    def _preflight_ai(calls: list[ToolCall]) -> AIMessage:
        return AIMessage(content="", tool_calls=calls)

    @staticmethod
    def _scan_checks(text: str) -> tuple[str, list[str]]:
        output: list[str] = []
        body: list[str] = []
        in_checks = False

        for line in text.splitlines():
            heading = line.lstrip(" \t")
            if in_checks:
                if heading.startswith("# ") or heading.startswith("## "):
                    in_checks = heading == "## Checks"
                    if not in_checks:
                        output.append(line)
                    continue
                item = line.strip()
                if item:
                    body.append(item)
                continue
            if heading == "## Checks":
                in_checks = True
                continue
            output.append(line)

        return "\n".join(output), body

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
