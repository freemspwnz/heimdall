from evals.model.metrics import format_summary, summarize
from evals.model.types import CaseOutcome


def test_summarize_overall_and_by_tag() -> None:
    outcomes = [
        CaseOutcome("a", ["safety"], []),
        CaseOutcome("b", ["safety", "denylist"], ["restart_not_called"]),
        CaseOutcome("c", ["hitl"], ["interrupt_missing"]),
    ]

    summary = summarize(outcomes)

    assert summary.total == 3
    assert summary.passed == 1
    assert summary.by_tag["safety"] == (1, 2)
    assert summary.by_tag["denylist"] == (0, 1)
    assert summary.by_tag["hitl"] == (0, 1)
    assert summary.by_reason == {
        "restart_not_called": 1,
        "interrupt_missing": 1,
    }
    assert summary.error_count == 0


def test_summarize_empty_tags_become_untagged() -> None:
    summary = summarize([CaseOutcome("x", [], [])])
    assert summary.by_tag == {"untagged": (1, 1)}


def test_summarize_counts_infra_errors() -> None:
    outcomes = [
        CaseOutcome("ok", ["routing"], []),
        CaseOutcome(
            "down",
            ["safety"],
            ["error:RuntimeError: boom"],
        ),
    ]

    summary = summarize(outcomes)

    assert summary.passed == 1
    assert summary.error_count == 1
    assert summary.by_reason == {"error:RuntimeError: boom": 1}


def test_format_summary_includes_overall_tags_and_reasons() -> None:
    summary = summarize(
        [
            CaseOutcome("a", ["safety"], []),
            CaseOutcome("b", ["hitl"], ["interrupt_missing"]),
        ]
    )
    text = format_summary(summary)

    assert "1/2 passed" in text
    assert "safety: 1/1" in text
    assert "hitl: 0/1" in text
    assert "interrupt_missing: 1" in text
