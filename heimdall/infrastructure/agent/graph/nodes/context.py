from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolCall, ToolMessage

from ...tools import ToolResult
from ..state import GraphState
from ..utils import _text

ContextProfile = Literal["investigate", "diagnose", "propose", "answer", "verify"]
FactsMode = Literal["index", "full"]
Section = Literal[
    "chunks",
    "facts:index",
    "facts:full",
    "notes",
    "hypothesis",
    "report",
    "proposed",
    "execution",
]

PROFILES: dict[ContextProfile, tuple[Section, ...]] = {
    "investigate": ("chunks", "notes", "hypothesis"),
    "diagnose": ("chunks", "facts:full", "notes"),
    "propose": ("chunks", "facts:full", "hypothesis", "report", "notes"),
    "answer": ("chunks", "facts:index", "notes"),
    "verify": ("proposed", "execution", "facts:full"),
}

_LABELS = {
    "chunks": "Знания из инвентаря и runbook",
    "facts:index": "Наблюдения",
    "facts:full": "Наблюдения",
    "notes": "Заметки расследования",
    "hypothesis": "Гипотеза",
    "report": "Предыдущий отчёт",
    "execution": "Результат команды",
}


def context(state: GraphState, profile: ContextProfile) -> str:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    messages = list(state.get("messages") or [])
    notes = _text(state.get("investigation_notes")).strip()
    hypothesis = _text(state.get("hypothesis")).strip()
    report = _text(state.get("report")).strip()
    proposed = state.get("proposed_action")
    execution = state.get("execution_result")
    parts = [f"Вопрос: {state['question']}"]
    for section in PROFILES[profile]:
        if section == "chunks":
            parts.append(f"{_LABELS[section]}:\n{_chunks_block(state)}")
        elif section == "facts:index":
            parts.append(f"{_LABELS[section]}:\n{_facts_block(messages, mode='index')}")
        elif section == "facts:full":
            parts.append(f"{_LABELS[section]}:\n{_facts_block(messages, mode='full')}")
        elif section == "notes":
            if notes:
                parts.append(f"{_LABELS[section]}:\n{notes}")
        elif section == "hypothesis":
            if hypothesis:
                parts.append(f"{_LABELS[section]}:\n{hypothesis}")
        elif section == "report":
            if report:
                parts.append(f"{_LABELS[section]}:\n{report}")
        elif section == "proposed":
            if proposed:
                parts.append(
                    "Действие:\n"
                    f"tool={_text(proposed.get('tool'))} "
                    f"target={_text(proposed.get('target'))}\n"
                    f"reason={_text(proposed.get('reason'))}\n"
                    f"risk={_text(proposed.get('risk'))}"
                )
        elif section == "execution":
            if execution is not None:
                parts.append(f"{_LABELS[section]}:\n{_execution_block(execution)}")
    return "\n\n".join(parts)


def _chunks_block(state: GraphState) -> str:
    chunks = state.get("retrieved_chunks") or []
    if not chunks:
        return "Runbook-и недоступны, опирайся только на факты из инструментов."
    return "\n".join(
        f"[{_text(chunk.get('source'))}] {_text(chunk.get('text'))}" for chunk in chunks
    )


def _facts_block(messages: list[BaseMessage], *, mode: FactsMode = "full") -> str:
    calls: dict[str, ToolCall] = {}
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                cid = str(tc.get("id") or "")
                if cid:
                    calls[cid] = tc

    blocks: list[str] = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        matched = calls.get(str(m.tool_call_id or ""))
        args = dict(matched.get("args") or {}) if matched else {}
        tool = m.name or (str(matched.get("name")) if matched else "") or "?"
        ok, error = _tool_status(m.artifact)
        status = "ок" if ok else f"ошибка: {error or 'unknown'}"
        call = _call_line(tool, args)
        header = f"[{tool}] {status}"
        if mode == "index":
            blocks.append(f"{header}\n{call}" if call else header)
            continue
        payload = m.content if isinstance(m.content, str) else str(m.content or "")
        if call:
            blocks.append(f"{header}\n{call}\n{payload}")
        else:
            blocks.append(f"{header}\n{payload}")
    return "\n\n".join(blocks) if blocks else "Фактов пока нет."


def _execution_block(execution: dict[str, object]) -> str:
    ok = bool(execution.get("ok"))
    status = "ок" if ok else f"ошибка: {_text(execution.get('error')) or 'unknown'}"
    container = _text(execution.get("container"))
    header = f"[restart] {status}"
    call = f"restart target={container}" if container else "restart"
    body = _text(execution.get("summary"))
    if not ok and not body:
        body = _text(execution.get("error"))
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
    return " ".join(str(p) for p in parts)
