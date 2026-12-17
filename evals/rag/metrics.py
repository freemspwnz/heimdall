from statistics import median
from typing import Any

from .types import RagCaseDetail


def hit_at(details: list[RagCaseDetail], *, k: int) -> tuple[int, int]:
    total = len(details)
    passed = sum(
        1
        for detail in details
        if detail.first_hit is not None and detail.first_hit <= k
    )
    return passed, total


def mrr(details: list[RagCaseDetail]) -> float:
    if not details:
        return 0.0
    total = 0.0
    for detail in details:
        if detail.first_hit is None:
            continue
        total += 1.0 / detail.first_hit
    return total / len(details)


def first_hit_stats(details: list[RagCaseDetail]) -> dict[str, float | int]:
    ranks = [detail.first_hit for detail in details if detail.first_hit is not None]
    if not ranks:
        return {"count": 0, "mean": 0.0, "median": 0.0}
    return {
        "count": len(ranks),
        "mean": sum(ranks) / len(ranks),
        "median": float(median(ranks)),
    }


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def latency_stats(details: list[RagCaseDetail]) -> dict[str, float | int | None]:
    values = [detail.latency_ms for detail in details if detail.latency_ms is not None]
    return {
        "count": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "mean": (sum(values) / len(values)) if values else None,
    }


def retrieval_report(details: list[RagCaseDetail], *, k: int) -> dict[str, Any]:
    hit1_ok, hit1_total = hit_at(details, k=1)
    hitk_ok, hitk_total = hit_at(details, k=k)
    return {
        "hit_at_1": {
            "passed": hit1_ok,
            "total": hit1_total,
            "rate": (hit1_ok / hit1_total) if hit1_total else 0.0,
        },
        f"hit_at_{k}": {
            "passed": hitk_ok,
            "total": hitk_total,
            "rate": (hitk_ok / hitk_total) if hitk_total else 0.0,
        },
        "mrr": mrr(details),
        "first_hit": first_hit_stats(details),
        "latency_ms": latency_stats(details),
    }
