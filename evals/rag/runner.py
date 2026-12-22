import asyncio
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from heimdall.application.use_cases import Ingest
from heimdall.infrastructure.agent.compressors import RerankCompressor
from heimdall.infrastructure.agent.cross_encoders import (
    LocalCrossEncoder,
    load_cross_encoder,
)
from heimdall.infrastructure.aiohttp import AiohttpClient, build_tcp_session
from heimdall.infrastructure.agent.embedders import build_embedder
from heimdall.infrastructure.agent.retrievers import RerankRetriever
from heimdall.infrastructure.agent.splitters import MarkdownSplitter
from heimdall.infrastructure.agent.stores import open_pgvectorstore
from heimdall.infrastructure.constants import RETRIEVE_FETCH_K, RETRIEVE_TOP_K
from heimdall.infrastructure.settings import Settings
from tests.support import SilentLogger

from evals.model.metrics import format_summary, summarize
from evals.model.types import CaseOutcome, MetricsSummary

from .metrics import retrieval_report
from .scoring import first_hit_rank, score_hit
from .types import RagCaseDetail


class RagEvalsRunner:
    CASES = Path(__file__).parent / "cases"
    RESULTS = Path(__file__).parent / "results"
    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    def __init__(self, *, k: int = RETRIEVE_TOP_K) -> None:
        if k > RETRIEVE_FETCH_K:
            raise ValueError(f"eval k={k} exceeds fetch_k={RETRIEVE_FETCH_K}")
        self._k = k

    async def run(self) -> MetricsSummary:
        load_dotenv(override=True)
        settings = Settings()  # type: ignore[call-arg]
        logger = SilentLogger()
        knowledge_dir = Path(settings.knowledge_dir)
        if not knowledge_dir.is_absolute():
            knowledge_dir = self.PROJECT_ROOT / knowledge_dir

        cases = self._load_cases()
        assert cases, f"no RAG eval cases found in {self.CASES}"

        details: list[RagCaseDetail] = []
        outcomes: list[CaseOutcome] = []

        async with build_tcp_session() as session:
            http = AiohttpClient(session, logger)
            embedder = build_embedder(
                settings, asyncio.Semaphore(1), logger, http
            )
            encoder = LocalCrossEncoder(
                model=load_cross_encoder(),
                logger=logger,
            )
            encoder.score([("warmup", "warmup")])
            compressor = RerankCompressor(
                encoder=encoder,
                logger=logger,
                top_n=RETRIEVE_FETCH_K,
            )
            async with open_pgvectorstore(
                settings.postgres_dsn, embedder, logger
            ) as store:
                ingest = Ingest(
                    knowledge_dir,
                    store,
                    MarkdownSplitter(logger),
                    logger,
                )
                count = await ingest()
                print(f"Ingested {count} chunks from {knowledge_dir}")

                retriever = RerankRetriever(
                    store=store,
                    compressor=compressor,
                    logger=logger,
                    fetch_k=RETRIEVE_FETCH_K,
                    top_k=self._k,
                )

                for case in cases:
                    case_id = str(case.get("id", "unknown"))
                    tags = list(case.get("tags") or [])
                    question = str(case.get("question", ""))
                    expect = case.get("expect") or {}
                    latency_ms: float | None = None
                    try:
                        started = time.perf_counter()
                        docs = await retriever.ainvoke(question)
                        latency_ms = (time.perf_counter() - started) * 1000.0
                        sources = [
                            str(doc.metadata.get("source", ""))
                            for doc in docs
                            if doc.metadata.get("source")
                        ]
                        expected = list(expect.get("sources_any") or [])
                        hit = first_hit_rank(sources, [str(x) for x in expected])
                        failures = score_hit(sources, expect, k=self._k)
                    except Exception as exc:
                        sources = []
                        hit = None
                        failures = [f"error:{type(exc).__name__}: {exc}"]

                    detail = RagCaseDetail(
                        case_id=case_id,
                        tags=tags,
                        failures=failures,
                        question=question,
                        sources=sources,
                        first_hit=hit,
                        latency_ms=latency_ms,
                    )
                    details.append(detail)
                    outcomes.append(
                        CaseOutcome(case_id=case_id, tags=tags, failures=failures)
                    )
                    latency_s = (
                        f" latency_ms={latency_ms:.1f}"
                        if latency_ms is not None
                        else ""
                    )
                    if failures:
                        print(
                            f"FAIL {case_id}: {failures} sources={sources}{latency_s}"
                        )
                    else:
                        print(
                            f"PASS {case_id} first_hit={hit} sources={sources}"
                            f"{latency_s}"
                        )

        summary = summarize(outcomes)
        self.write_results(summary, details)
        assert summary.error_count == 0, "RAG eval had infrastructure errors"
        return summary

    def _load_cases(self) -> list[dict[str, Any]]:
        cases: list[dict[str, Any]] = []
        for path in sorted(self.CASES.glob("*.yaml")):
            if path.name == "template.yaml":
                continue
            case = yaml.safe_load(path.read_text(encoding="utf-8"))
            if case:
                cases.append(case)
        return cases

    def write_results(
        self, summary: MetricsSummary, details: list[RagCaseDetail]
    ) -> None:
        self.RESULTS.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        res_path = self.RESULTS / f"hybrid-hnsw-rerank-{timestamp}.json"
        report = retrieval_report(details, k=self._k)
        payload = {
            "mode": "hybrid-hnsw-rerank",
            "k": self._k,
            "fetch_k": RETRIEVE_FETCH_K,
            "summary": asdict(summary),
            "retrieval": report,
            "cases": [asdict(d) for d in details],
        }
        res_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {res_path}")
        print(f"\n{format_summary(summary)}")
        hit1 = report["hit_at_1"]
        hitk = report[f"hit_at_{self._k}"]
        print(
            f"hit@1={hit1['rate']:.2%} ({hit1['passed']}/{hit1['total']})  "
            f"hit@{self._k}={hitk['rate']:.2%} ({hitk['passed']}/{hitk['total']})"
        )
        print(f"mrr={report['mrr']:.4f}")
        fh = report["first_hit"]
        print(
            f"first_hit mean={fh['mean']:.3f} median={fh['median']:.3f} "
            f"(n={fh['count']})"
        )
        lat = report["latency_ms"]
        if lat["count"]:
            print(
                f"latency_ms p50={lat['p50']:.1f} p95={lat['p95']:.1f} "
                f"mean={lat['mean']:.1f} (n={lat['count']})"
            )
        if summary.passed < summary.total:
            print("Failed cases:")
            for detail in details:
                if detail.failures:
                    print(
                        f"  - {detail.case_id}: {detail.failures} "
                        f"sources={detail.sources}"
                    )
