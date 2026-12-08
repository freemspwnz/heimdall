from typing import Any, TypedDict

from heimdall.domain.models import Action

from .utils import EMPTY_REPORT, _text

StateUpdate = dict[str, object]


class GraphState(TypedDict):
    question: str
    retrieved_chunks: list[dict[str, object]]
    observations: list[dict[str, object]]
    hypothesis: str | None
    confidence: float | None
    investigate_rounds: int
    proposed_action: dict[str, object] | None
    human_decision: str | None
    execution_result: dict[str, object] | None
    report: str | None
    investigation_notes: str | None
    investigate_gained_observations: bool
    question_kind: str | None
    runbooks: list[str]


def is_interrupted(state: dict[str, Any]) -> bool:
    return bool(state.get("__interrupt__"))


def pending_action(state: dict[str, Any]) -> Action | None:
    interrupts = state.get("__interrupt__")
    if not isinstance(interrupts, list | tuple) or not interrupts:
        return None
    value = getattr(interrupts[0], "value", None)
    if not isinstance(value, dict):
        return None
    proposed = value.get("proposed_action")
    if not isinstance(proposed, dict):
        return None
    return Action(
        tool=_text(proposed.get("tool")) or "restart",
        target=_text(proposed.get("target")),
        reason=_text(proposed.get("reason")),
        risk=_text(proposed.get("risk")),
    )


def report(state: dict[str, Any]) -> str:
    value = state.get("report")
    if isinstance(value, str) and value:
        return value
    return EMPTY_REPORT
