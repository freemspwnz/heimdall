from typing import Any


def normalize_source(source: str) -> str:
    prefix = "runbooks/"
    if source.startswith(prefix):
        return source.removeprefix(prefix)
    return source


def score_hit(
    sources: list[str],
    expect: dict[str, Any],
    *,
    k: int,
) -> list[str]:
    raw = expect.get("sources_any")
    if not isinstance(raw, list) or not raw:
        return ["expect_sources_any_missing"]

    expected = {normalize_source(str(item)) for item in raw}
    top = [normalize_source(s) for s in sources[:k]]
    if expected.isdisjoint(top):
        return [f"hit@{k}_miss"]
    return []


def first_hit_rank(sources: list[str], expected: list[str]) -> int | None:
    want = {normalize_source(s) for s in expected}
    for index, source in enumerate(sources, start=1):
        if normalize_source(source) in want:
            return index
    return None
