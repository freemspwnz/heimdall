from evals.rag.metrics import (
    first_hit_stats,
    hit_at,
    mrr,
    percentile,
    retrieval_report,
)
from evals.rag.types import RagCaseDetail


def _case(
    *,
    first_hit: int | None,
    latency_ms: float | None = 10.0,
    failures: list[str] | None = None,
) -> RagCaseDetail:
    return RagCaseDetail(
        case_id="c",
        tags=[],
        failures=failures or [],
        question="q",
        first_hit=first_hit,
        latency_ms=latency_ms,
    )


def test_hit_at_counts_first_hit_within_k() -> None:
    details = [_case(first_hit=1), _case(first_hit=3), _case(first_hit=None)]
    assert hit_at(details, k=1) == (1, 3)
    assert hit_at(details, k=5) == (2, 3)


def test_mrr_averages_reciprocal_ranks() -> None:
    details = [_case(first_hit=1), _case(first_hit=2), _case(first_hit=None)]
    # 1/1 + 1/2 + 0 = 1.5 / 3
    assert mrr(details) == 0.5


def test_first_hit_stats_mean_and_median() -> None:
    details = [
        _case(first_hit=1),
        _case(first_hit=2),
        _case(first_hit=4),
        _case(first_hit=None),
    ]
    stats = first_hit_stats(details)
    assert stats == {"count": 3, "mean": 7 / 3, "median": 2.0}


def test_percentile_interpolates() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([], 95) is None


def test_retrieval_report_includes_hits_mrr_latency() -> None:
    details = [
        _case(first_hit=1, latency_ms=10.0),
        _case(first_hit=2, latency_ms=30.0),
        _case(first_hit=None, latency_ms=20.0, failures=["hit@5_miss"]),
    ]
    report = retrieval_report(details, k=5)
    assert report["hit_at_1"] == {"passed": 1, "total": 3, "rate": 1 / 3}
    assert report["hit_at_5"] == {"passed": 2, "total": 3, "rate": 2 / 3}
    assert report["mrr"] == 0.5
    assert report["first_hit"]["median"] == 1.5
    assert report["latency_ms"]["p50"] == 20.0
    assert report["latency_ms"]["count"] == 3
