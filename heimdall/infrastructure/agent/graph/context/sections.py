from typing import Literal

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, ToolCall, ToolMessage

from ...tools import ToolResult
from ..state import GraphState
from ..utils import _text

FactsMode = Literal["index", "full"]


def pack(*parts: str | None) -> str:
    return "\n\n".join(part for part in parts if part)


def question(state: GraphState) -> str:
    return f"Вопрос: {state['question']}"


def documents(state: GraphState) -> str:
    items = state.get("documents") or []
    if not items:
        body = "Runbook-и недоступны, опирайся только на факты из инструментов."
    else:
        parts: list[str] = []
        for doc in items:
            if isinstance(doc, Document):
                source = _text(doc.metadata.get("source"))
                parts.append(f"[{source}] {doc.page_content}")
        body = "\n".join(parts)
    return f"Знания из инвентаря и runbook:\n{body}"


def facts(state: GraphState, *, mode: FactsMode = "full") -> str:
    messages = list(state.get("messages") or [])
    return f"Наблюдения:\n{facts_block(messages, mode=mode)}"


def notes(state: GraphState) -> str | None:
    text = _text(state.get("investigation_notes")).strip()
    if not text:
        return None
    return f"Заметки расследования:\n{text}"


def hypothesis(state: GraphState) -> str | None:
    text = _text(state.get("hypothesis")).strip()
    if not text:
        return None
    return f"Гипотеза:\n{text}"


def report(state: GraphState) -> str | None:
    text = _text(state.get("report")).strip()
    if not text:
        return None
    return f"Предыдущий отчёт:\n{text}"


def proposed(state: GraphState) -> str | None:
    action = state.get("proposed_action")
    if not action:
        return None
    return (
        "Действие:\n"
        f"tool={_text(action.get('tool'))} "
        f"target={_text(action.get('target'))}\n"
        f"reason={_text(action.get('reason'))}\n"
        f"risk={_text(action.get('risk'))}"
    )


def execution(state: GraphState) -> str | None:
    result = state.get("execution_result")
    if result is None:
        return None
    return f"Результат команды:\n{_execution_block(result)}"


def facts_block(messages: list[BaseMessage], *, mode: FactsMode = "full") -> str:
    calls: dict[str, ToolCall] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls or []:
                call_id = str(tool_call.get("id") or "")
                if call_id:
                    calls[call_id] = tool_call

    blocks: list[str] = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        matched = calls.get(str(message.tool_call_id or ""))
        args = dict(matched.get("args") or {}) if matched else {}
        tool = message.name or (str(matched.get("name")) if matched else "") or "?"
        ok, error = _tool_status(message.artifact)
        status = "ок" if ok else f"ошибка: {error or 'unknown'}"
        call = _call_line(tool, args)
        header = f"[{tool}] {status}"
        if mode == "index":
            blocks.append(f"{header}\n{call}" if call else header)
            continue
        if isinstance(message.content, str):
            payload = message.content
        else:
            payload = str(message.content or "")
        if call:
            blocks.append(f"{header}\n{call}\n{payload}")
        else:
            blocks.append(f"{header}\n{payload}")
    return "\n\n".join(blocks) if blocks else "Фактов пока нет."


def _execution_block(result: dict[str, object]) -> str:
    ok = bool(result.get("ok"))
    status = "ок" if ok else f"ошибка: {_text(result.get('error')) or 'unknown'}"
    container = _text(result.get("container"))
    header = f"[restart] {status}"
    call = f"restart target={container}" if container else "restart"
    body = _text(result.get("summary"))
    if not ok and not body:
        body = _text(result.get("error"))
    if body:
        return f"{header}\n{call}\n{body}"
    return f"{header}\n{call}"


def _tool_status(artifact: ToolResult | object) -> tuple[bool, str | None]:
    if isinstance(artifact, ToolResult):
        return artifact.ok, artifact.error
    if isinstance(artifact, dict):
        err = artifact.get("error")
        return bool(artifact.get("ok", True)), err if isinstance(err, str) else None
    return True, None


def _call_line(tool: str, args: dict[str, object]) -> str:
    parts = [tool] if tool else []
    target = args.get("container") or args.get("job")
    if target:
        parts.append(f"target={target}")
    if since := args.get("since"):
        parts.append(f"since={since}")
    if query := args.get("query"):
        parts.append(f"query={query}")
    if filter_ := args.get("filter"):
        parts.append(f"filter={filter_}")
    if tail := args.get("tail"):
        parts.append(f"tail={tail}")
    return " ".join(str(part) for part in parts)
