from typing import Literal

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
    "investigate": ("chunks", "facts:index", "notes", "hypothesis"),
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


def context(
    state: GraphState,
    profile: ContextProfile,
    observations: list[dict[str, object]] | None = None,
) -> str:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    facts = state.get("observations") or [] if observations is None else observations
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
            parts.append(f"{_LABELS[section]}:\n{_facts_block(facts, mode='index')}")
        elif section == "facts:full":
            parts.append(f"{_LABELS[section]}:\n{_facts_block(facts, mode='full')}")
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
                parts.append(
                    f"{_LABELS[section]}:\n{_facts_block([execution], mode='full')}"
                )
    return "\n\n".join(parts)


def _chunks_block(state: GraphState) -> str:
    chunks = state.get("retrieved_chunks") or []
    if not chunks:
        return "Runbook-и недоступны, опирайся только на факты из инструментов."
    return "\n".join(
        f"[{_text(chunk.get('source'))}] {_text(chunk.get('text'))}" for chunk in chunks
    )


def _facts_block(
    observations: list[dict[str, object]],
    *,
    mode: FactsMode = "full",
) -> str:
    if not observations:
        return "Фактов пока нет."
    blocks: list[str] = []
    for observation in observations:
        source = _text(observation.get("source"))
        if observation.get("ok"):
            status = "ок"
        else:
            status = f"ошибка: {_text(observation.get('error'))}"
        header = f"[{source}] {status}"
        call = _call_line(observation)
        if mode == "index":
            blocks.append(f"{header}\n{call}" if call else header)
            continue
        payload = _text(observation.get("payload"))
        if call:
            blocks.append(f"{header}\n{call}\n{payload}")
        else:
            blocks.append(f"{header}\n{payload}")
    return "\n\n".join(blocks)


def _call_line(observation: dict[str, object]) -> str:
    parts: list[str] = []
    tool = _text(observation.get("tool"))
    target = _text(observation.get("target"))
    since = _text(observation.get("since"))
    query = _text(observation.get("query"))
    if tool:
        parts.append(tool)
    if target:
        parts.append(f"target={target}")
    if since:
        parts.append(f"since={since}")
    if query:
        parts.append(f"query={query}")
    return " ".join(parts)
