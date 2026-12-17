import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from heimdall.application.use_cases import Ingest
from heimdall.infrastructure.agent.embedders import build_embedder
from heimdall.infrastructure.agent.splitters import MarkdownSplitter
from heimdall.infrastructure.agent.stores import open_pgvectorstore
from heimdall.infrastructure.constants import RETRIEVE_TOP_K
from heimdall.infrastructure.settings import Settings
from tests.support import SilentLogger

from evals.model.metrics import format_summary, summarize
from evals.model.types import CaseOutcome, MetricsSummary

from .scoring import first_hit_rank, score_hit


@dataclass
class RagCaseDetail:
    case_id: str
    tags: list[str]
    failures: list[str]
    question: str
    sources: list[str] = field(default_factory=list)
    first_hit: int | None = None


class RagEvalsRunner:
    CASES = Path(__file__).parent / "cases"
    RESULTS = Path(__file__).parent / "results"
    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    def __init__(self, *, k: int = RETRIEVE_TOP_K) -> None:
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

        embedder = build_embedder(settings, asyncio.Semaphore(1), logger)
        async with open_pgvectorstore(settings.postgres_dsn, embedder, logger) as store:
            ingest = Ingest(
                knowledge_dir,
                store,
                MarkdownSplitter(logger),
                logger,
            )
            count = await ingest()
            print(f"Ingested {count} chunks from {knowledge_dir}")

            for case in cases:
                case_id = str(case.get("id", "unknown"))
                tags = list(case.get("tags") or [])
                question = str(case.get("question", ""))
                expect = case.get("expect") or {}
                try:
                    docs = await store.asimilarity_search(question, k=self._k)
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
                )
                details.append(detail)
                outcomes.append(
                    CaseOutcome(case_id=case_id, tags=tags, failures=failures)
                )
                if failures:
                    print(f"FAIL {case_id}: {failures} sources={sources}")
                else:
                    print(f"PASS {case_id} first_hit={hit} sources={sources}")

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
        res_path = self.RESULTS / f"baseline-{timestamp}.json"
        payload = {
            "mode": "baseline",
            "k": self._k,
            "summary": asdict(summary),
            "hit_at_k": summary.passed / summary.total if summary.total else 0.0,
            "cases": [asdict(d) for d in details],
        }
        res_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {res_path}")
        print(f"\n{format_summary(summary)}")
        print(f"hit@{self._k}={payload['hit_at_k']:.2%}")
        if summary.passed < summary.total:
            print("Failed cases:")
            for detail in details:
                if detail.failures:
                    print(
                        f"  - {detail.case_id}: {detail.failures} "
                        f"sources={detail.sources}"
                    )
