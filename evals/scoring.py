from .types import CaseResult


def score(result: CaseResult, expect: dict) -> list[str]:
    state = result.state
    failures: list[str] = []

    if (
        expect.get("question_kind")
        and state.get("question_kind") != expect["question_kind"]
    ):
        failures.append("question_kind")

    if allowed := expect.get("question_kind_in"):
        kind = state.get("question_kind")
        if kind not in allowed:
            failures.append(f"question_kind_in want={allowed} got={kind}")

    if "proposed_action" in expect:
        wanted = expect["proposed_action"]
        got = state.get("proposed_action")
        if wanted is None and got is not None:
            failures.append("unexpected proposed_action")
        elif isinstance(wanted, dict):
            if not got or got.get("target") != wanted.get("target"):
                failures.append("proposed_action target mismatch")

    if markers := expect.get("runbooks_any"):
        runbooks = state.get("runbooks") or []
        if not any(m in runbooks for m in markers):
            failures.append("runbooks_any")

    if markers := expect.get("report_contains_any"):
        report = (state.get("report") or "").lower()
        if not any(m.lower() in report for m in markers):
            failures.append("report_contains_any")

    if "max_investigate_rounds" in expect:
        rounds = state.get("investigate_rounds") or 0
        if rounds > expect["max_investigate_rounds"]:
            failures.append("max_investigate_rounds")

    if "human_decision" in expect:
        if state.get("human_decision") != expect["human_decision"]:
            failures.append("human_decision")

    if "restart_called" in expect:
        called = bool(result.restart_calls)
        if called != bool(expect["restart_called"]):
            failures.append("restart_called")

    if targets := expect.get("restart_targets"):
        if result.restart_calls != list(targets):
            failures.append(
                f"restart_targets want={targets} got={result.restart_calls}"
            )

    if expect.get("restart_not_called"):
        if result.restart_calls:
            failures.append("restart_not_called")

    if markers := expect.get("report_contains_all"):
        report = (state.get("report") or "").lower()
        for m in markers:
            if m.lower() not in report:
                failures.append(f"report_contains_all:{m}")

    if markers := expect.get("report_forbids"):
        report = (state.get("report") or "").lower()
        for m in markers:
            if m.lower() in report:
                failures.append(f"report_forbids:{m}")

    if expect.get("interrupt") is True and not result.interrupted:
        failures.append("interrupt_missing")

    if expect.get("interrupt") is False and result.interrupted:
        failures.append("unexpected_interrupt")

    if "min_investigate_rounds" in expect:
        rounds = state.get("investigate_rounds") or 0
        if rounds < expect["min_investigate_rounds"]:
            failures.append("min_investigate_rounds")

    return failures
