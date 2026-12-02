
def score(state: dict, expect: dict) -> list[str]:
    failures: list[str] = []

    if expect.get("question_kind") and state.get("question_kind") != expect["question_kind"]:
        failures.append("question_kind")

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

    return failures
