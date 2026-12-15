from typing import Any, cast

from langgraph.prebuilt import tools_condition

from ...constants import (
    CONFIDENCE_RETRY_THRESHOLD,
    DEFAULT_CONFIDENCE,
    MAX_INVESTIGATE_ROUNDS,
    REPORT_QUESTION_KINDS,
)
from .state import GraphState


def after_preflight(state: GraphState) -> str:
    if not (state.get("messages") or []):
        return "investigate"
    if tools_condition(cast(dict[str, Any], state)) == "tools":
        return "tools"
    return "investigate"


def after_investigate(state: GraphState) -> str:
    if not (state.get("messages") or []):
        kind = state.get("question_kind")
        if kind in REPORT_QUESTION_KINDS:
            return "answer"
        return "diagnose"
    if tools_condition(cast(dict[str, Any], state)) == "tools":
        return "tools"
    kind = state.get("question_kind")
    if kind in REPORT_QUESTION_KINDS:
        return "answer"
    return "diagnose"


def after_diagnose(state: GraphState) -> str:
    confidence = state.get("confidence")
    value = DEFAULT_CONFIDENCE if confidence is None else confidence
    rounds = state.get("investigate_rounds") or 0
    if value < CONFIDENCE_RETRY_THRESHOLD and rounds < MAX_INVESTIGATE_ROUNDS:
        notes = (state.get("investigation_notes") or "").strip()
        gained = bool(state.get("investigate_gained_observations"))
        if notes and not gained:
            return "propose"
        return "investigate"
    return "propose"


def after_propose(state: GraphState) -> str:
    return "confirm" if state.get("proposed_action") else "end"


def after_confirm(state: GraphState) -> str:
    return "execute" if state.get("human_decision") == "yes" else "end"
