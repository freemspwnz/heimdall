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

            stripped, jobs = self._scan_fences(doc.page_content)
            docs_out.append(
                Document(page_content=stripped, metadata=dict(doc.metadata))
            )

            for kind, body_lines in jobs:
                if kind == "unclosed" or body_lines is None:
                    self._logger.warning("bad heimdall-calls fence in document")
                    continue
                for line in body_lines:
                    parsed = self._parse_call_line(line)
                    if parsed is None:
                        self._logger.warning("bad heimdall-calls line: {}", line)
                        continue
                    name, arguments = parsed
                    if name not in self._allowed_tools:
                        self._logger.warning("unknown preflight tool: {}", name)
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
    def _scan_fences(
        text: str,
    ) -> tuple[str, list[tuple[str, list[str] | None]]]:
        output: list[str] = []
        jobs: list[tuple[str, list[str] | None]] = []
        fragment: list[str] | None = None
        body: list[str] = []

        for line in text.splitlines():
            if fragment is None:
                if preflight._is_opener(line):
                    fragment = [line]
                    body = []
                else:
                    output.append(line)
                continue

            if preflight._is_closer(line):
                jobs.append(("run", body))
                fragment = None
                body = []
            elif preflight._is_opener(line):
                jobs.append(("unclosed", None))
                output.extend(fragment)
                fragment = [line]
                body = []
            else:
                fragment.append(line)
                stripped = line.strip()
                if stripped:
                    body.append(stripped)

        if fragment is not None:
            jobs.append(("unclosed", None))
            output.extend(fragment)

        return "\n".join(output), jobs

    @staticmethod
    def _is_opener(line: str) -> bool:
        content = line.lstrip(" \t")
        marker = "```heimdall-calls"
        return content.startswith(marker) and not content[len(marker) :].strip(" ")

    @staticmethod
    def _is_closer(line: str) -> bool:
        content = line.lstrip(" \t")
        marker = "```"
        return content.startswith(marker) and not content[len(marker) :].strip(" ")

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
