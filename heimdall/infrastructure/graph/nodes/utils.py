from typing import Literal

from ..prompts import COVERAGE_NOTE, EMPTY_REPORT
from ..state import GraphState

EMPTY_PAYLOADS = frozenset({"no streams", "no data"})

ContextProfile = Literal["investigate", "diagnose", "propose", "answer", "verify"]
FactsMode = Literal["index", "full"]


def _context(
    state: GraphState,
    profile: ContextProfile,
    observations: list[dict[str, object]] | None = None,
) -> str:
    question = state["question"]
    facts = state.get("observations") or [] if observations is None else observations
    notes = _text(state.get("investigation_notes")).strip()
    hypothesis = _text(state.get("hypothesis")).strip()
    report = _text(state.get("report")).strip()
    proposed = state.get("proposed_action")
    execution = state.get("execution_result")

    parts = [f"Вопрос: {question}"]

    if profile == "investigate":
        parts.append(f"Знания из инвентаря и runbook:\n{_chunks_block(state)}")
        parts.append(f"Наблюдения:\n{_facts_block(facts, mode='index')}")
        if notes:
            parts.append(f"Заметки расследования:\n{notes}")
        if hypothesis:
            parts.append(f"Гипотеза:\n{hypothesis}")

    elif profile == "diagnose":
        parts.append(f"Знания из инвентаря и runbook:\n{_chunks_block(state)}")
        parts.append(f"Наблюдения:\n{_facts_block(facts, mode='full')}")
        if notes:
            parts.append(f"Заметки расследования:\n{notes}")

    elif profile == "propose":
        parts.append(f"Знания из инвентаря и runbook:\n{_chunks_block(state)}")
        parts.append(f"Наблюдения:\n{_facts_block(facts, mode='full')}")
        if hypothesis:
            parts.append(f"Гипотеза:\n{hypothesis}")
        if report:
            parts.append(f"Предыдущий отчёт:\n{report}")
        if notes:
            parts.append(f"Заметки расследования:\n{notes}")

    elif profile == "answer":
        parts.append(f"Знания из инвентаря и runbook:\n{_chunks_block(state)}")
        parts.append(f"Наблюдения:\n{_facts_block(facts, mode='index')}")
        if notes:
            parts.append(f"Заметки расследования:\n{notes}")

    elif profile == "verify":
        if proposed:
            parts.append(
                "Действие:\n"
                f"tool={_text(proposed.get('tool'))} "
                f"target={_text(proposed.get('target'))}\n"
                f"reason={_text(proposed.get('reason'))}\n"
                f"risk={_text(proposed.get('risk'))}"
            )
        if execution is not None:
            parts.append(
                f"Результат команды:\n{_facts_block([execution], mode='full')}"
            )
        parts.append(f"Наблюдения:\n{_facts_block(facts, mode='full')}")

    else:
        raise ValueError(f"Unknown profile: {profile}")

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


def _final_report(
    state: GraphState,
    report: str,
    observations: list[dict[str, object]] | None = None,
) -> str:
    text = report or _text(state.get("hypothesis")) or EMPTY_REPORT
    facts = state.get("observations") or [] if observations is None else observations
    if _has_coverage_gap(facts):
        text = _append(text, COVERAGE_NOTE)
    return text


def _has_coverage_gap(observations: list[dict[str, object]]) -> bool:
    for observation in observations:
        if not observation.get("ok"):
            return True
        if _text(observation.get("payload")).strip() in EMPTY_PAYLOADS:
            return True
    return False


def _append(text: str, note: str) -> str:
    if note in text:
        return text
    return f"{text}\n{note}".strip()


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    return ""
