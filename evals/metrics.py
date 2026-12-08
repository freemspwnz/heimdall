from collections import Counter, defaultdict

from .types import CaseOutcome, MetricsSummary


def summarize(outcomes: list[CaseOutcome]) -> MetricsSummary:
    total = len(outcomes)
    passed = sum(1 for o in outcomes if not o.failures)
    error_count = sum(
        1 for o in outcomes if any(f.startswith("error:") for f in o.failures)
    )

    tag_passed: dict[str, int] = defaultdict(int)
    tag_total: dict[str, int] = defaultdict(int)
    reasons: Counter[str] = Counter()

    for outcome in outcomes:
        tags = outcome.tags or ["untagged"]
        ok = not outcome.failures
        for tag in tags:
            tag_total[tag] += 1
            if ok:
                tag_passed[tag] += 1
        reasons.update(outcome.failures)

    by_tag = {tag: (tag_passed[tag], tag_total[tag]) for tag in sorted(tag_total)}
    return MetricsSummary(
        total=total,
        passed=passed,
        by_tag=by_tag,
        by_reason=dict(reasons),
        error_count=error_count,
    )


def format_summary(s: MetricsSummary) -> str:
    lines = [
        f"Metrics: {s.passed}/{s.total} passed"
        + (f", errors={s.error_count}" if s.error_count else ""),
    ]
    if s.by_tag:
        lines.append("By tag:")
        for tag, (ok, total) in s.by_tag.items():
            lines.append(f"  {tag}: {ok}/{total}")
    if s.by_reason:
        lines.append("By reason:")
        for reason, count in sorted(s.by_reason.items()):
            lines.append(f"  {reason}: {count}")
    return "\n".join(lines)
