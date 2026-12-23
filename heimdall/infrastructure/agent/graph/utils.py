from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .state import GraphState

from langchain_core.messages import BaseMessage, ToolMessage

from ..tools import ToolResult

COVERAGE_NOTE = "Часть источников ничего не вернула: покрытие наблюдаемости неполное."
EMPTY_REPORT = "Данных не хватило, чтобы сделать вывод."
EMPTY_PAYLOADS = frozenset({"no streams", "no data"})
_RUNBOOKS_PREFIX = "runbooks/"


def _final_report(
    state: GraphState,
    report: str,
    *,
    post: list[ToolResult] | None = None,
) -> str:
    text = report or _text(state.get("hypothesis")) or EMPTY_REPORT
    if _has_coverage_gap(list(state.get("messages") or []), post or []):
        text = _append(text, COVERAGE_NOTE)
    return text


def _has_coverage_gap(
    messages: list[BaseMessage],
    post: list[ToolResult],
) -> bool:
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        art = m.artifact
        if isinstance(art, ToolResult):
            if not art.ok:
                return True
            body = art.for_model().strip()
        elif isinstance(art, dict):
            if not art.get("ok", True):
                return True
            body = _text(m.content).strip()
        else:
            body = _text(m.content).strip()
        if body in EMPTY_PAYLOADS:
            return True
    for result in post:
        if not result.ok:
            return True
        if result.for_model().strip() in EMPTY_PAYLOADS:
            return True
    return False


def _append(text: str, note: str) -> str:
    if note in text:
        return text
    return f"{text}\n{note}".strip()


def _runbook_source(name: str) -> str:
    return f"{_RUNBOOKS_PREFIX}{name}"


def _runbook_name(source: object) -> str | None:
    """runbooks/postgres.md -> postgres.md; anything else is not a runbook."""
    if not isinstance(source, str) or not source.startswith(_RUNBOOKS_PREFIX):
        return None
    name = source.removeprefix(_RUNBOOKS_PREFIX)
    if "/" in name or not name.endswith(".md"):
        return None
    return name


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    return ""
