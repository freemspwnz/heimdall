from collections.abc import Mapping

COVERAGE_NOTE = "Часть источников ничего не вернула: покрытие наблюдаемости неполное."
EMPTY_REPORT = "Данных не хватило, чтобы сделать вывод."

EMPTY_PAYLOADS = frozenset({"no streams", "no data"})


def _final_report(
    state: Mapping[str, object],
    report: str,
    observations: list[dict[str, object]] | None = None,
) -> str:
    text = report or _text(state.get("hypothesis")) or EMPTY_REPORT
    facts = state.get("observations") or [] if observations is None else observations
    if not isinstance(facts, list):
        facts = []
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
