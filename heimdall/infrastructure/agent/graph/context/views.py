from ..state import GraphState
from .sections import (
    documents,
    execution,
    facts,
    hypothesis,
    notes,
    pack,
    proposed,
    question,
    report,
)


def investigate_context(state: GraphState) -> str:
    return pack(
        question(state),
        documents(state),
        notes(state),
        hypothesis(state),
    )


def diagnose_context(state: GraphState) -> str:
    return pack(
        question(state),
        documents(state),
        facts(state, mode="full"),
        notes(state),
    )


def propose_context(state: GraphState) -> str:
    return pack(
        question(state),
        documents(state),
        facts(state, mode="full"),
        hypothesis(state),
        report(state),
        notes(state),
    )


def answer_context(state: GraphState) -> str:
    return pack(
        question(state),
        documents(state),
        facts(state, mode="index"),
        notes(state),
    )


def verify_context(state: GraphState) -> str:
    return pack(
        question(state),
        proposed(state),
        execution(state),
        facts(state, mode="full"),
    )
