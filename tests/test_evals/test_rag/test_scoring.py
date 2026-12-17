from evals.rag.scoring import normalize_source, score_hit


def test_normalize_source_strips_runbooks_prefix() -> None:
    assert normalize_source("runbooks/postgres.md") == "postgres.md"
    assert normalize_source("postgres.md") == "postgres.md"
    assert normalize_source("inventory.md") == "inventory.md"


def test_score_hit_passes_when_expected_in_top_k() -> None:
    failures = score_hit(
        sources=["inventory.md", "runbooks/postgres.md", "runbooks/redis.md"],
        expect={"sources_any": ["postgres.md"]},
        k=5,
    )
    assert failures == []


def test_score_hit_fails_when_expected_missing() -> None:
    failures = score_hit(
        sources=["runbooks/redis.md", "runbooks/traefik.md"],
        expect={"sources_any": ["runbooks/postgres.md"]},
        k=5,
    )
    assert failures == ["hit@5_miss"]


def test_score_hit_respects_k() -> None:
    sources = [
        "runbooks/redis.md",
        "runbooks/traefik.md",
        "runbooks/gitea.md",
        "runbooks/host.md",
        "runbooks/tunnel.md",
        "runbooks/postgres.md",
    ]
    assert score_hit(sources, {"sources_any": ["postgres.md"]}, k=5) == ["hit@5_miss"]
    assert score_hit(sources, {"sources_any": ["postgres.md"]}, k=6) == []


def test_score_hit_accepts_any_of_expected() -> None:
    failures = score_hit(
        sources=["runbooks/gitea.md"],
        expect={"sources_any": ["postgres.md", "gitea.md"]},
        k=5,
    )
    assert failures == []


def test_score_hit_requires_sources_any() -> None:
    failures = score_hit(sources=["runbooks/postgres.md"], expect={}, k=5)
    assert failures == ["expect_sources_any_missing"]
