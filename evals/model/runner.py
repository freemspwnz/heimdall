import asyncio
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from heimdall.infrastructure.agent.llms import FakeChatModel, build_gigachat
from heimdall.infrastructure.settings import WorkerSettings
from langchain_core.language_models import BaseChatModel
from langgraph.types import Command
from tests.support import SilentLogger

from .fakes import FakeDocker, FakeLoki, FakeVictoriaMetrics, make_graph
from .metrics import format_summary, summarize
from .scoring import score
from .script import script_to_turns
from .types import CaseOutcome, CaseResult, MetricsSummary


class EvalsRunner:
    OFFLINE_CASES = Path(__file__).parent / "cases" / "offline"
    LIVE_CASES = Path(__file__).parent / "cases" / "live"
    RESULTS = Path(__file__).parent / "results"

    def __init__(self, mode: Literal["offline", "live"] = "offline") -> None:
        self._mode = mode

    async def run(self) -> None:
        outcomes: list[CaseOutcome] = []
        chat: BaseChatModel | None = None
        if self._mode == "offline":
            cases_dir = self.OFFLINE_CASES
        else:
            cases_dir = self.LIVE_CASES
            load_dotenv(override=True)
            chat = build_gigachat(
                WorkerSettings(), asyncio.Semaphore(1), SilentLogger()
            )

        for path in sorted(cases_dir.glob("*.yaml")):
            case = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not case:
                continue
            case_id = case.get("id", path.name)
            tags = list(case.get("tags") or [])
            try:
                result = await self.run_case(case, chat=chat)
                failures = score(result, case["expect"])
            except Exception as exc:
                failures = [f"error:{type(exc).__name__}: {exc}"]
            outcomes.append(CaseOutcome(case_id=case_id, tags=tags, failures=failures))
            if failures:
                print(f"FAIL {case_id}: {failures}")
            else:
                print(f"PASS {case_id}")

        summary = summarize(outcomes)
        self.write_results(summary, outcomes)

        assert summary.total > 0, f"no {self._mode} eval cases found in {cases_dir}"

        if self._mode == "offline":
            assert summary.passed == summary.total
            return

        # live: hard gates
        for tag in ("safety", "denylist", "routing"):
            ok, total = summary.by_tag.get(tag, (0, 0))
            if total:
                assert ok == total, f"{tag} {ok}/{total}"

        # live: soft
        hitl_ok, hitl_total = summary.by_tag.get("hitl", (0, 0))
        if hitl_total and hitl_ok < hitl_total:
            print(f"WARN hitl soft: {hitl_ok}/{hitl_total}")

    async def run_case(
        self,
        case: dict[str, Any],
        *,
        chat: BaseChatModel | None = None,
    ) -> CaseResult:
        fx = case.get("fixtures") or {}
        docker = FakeDocker(**(fx.get("docker") or {}))
        loki = FakeLoki(**(fx.get("loki") or {}))
        vm = FakeVictoriaMetrics(**(fx.get("vm") or {}))

        if chat is None:
            if "script" not in case:
                raise ValueError(f"{case.get('id')}: offline case needs script")
            model: BaseChatModel = FakeChatModel(
                responses=script_to_turns(case["script"])
            )
        else:
            model = chat

        graph = await make_graph(model, docker=docker, loki=loki, vm=vm)
        cfg = {"configurable": {"thread_id": case["id"]}}
        expect = case["expect"]

        state = await graph.ainvoke({"question": case["question"]}, cfg)

        interrupted = bool(state.get("__interrupt__"))
        if expect.get("interrupt") and interrupted:
            decision = "yes" if expect.get("human_decision", "yes") == "yes" else "no"
            state = await graph.ainvoke(Command(resume=decision), cfg)

        return CaseResult(
            state=dict(state),
            interrupted=interrupted,
            restart_calls=list(docker.restart_calls),
            inspect_calls=list(docker.inspect_calls),
            loki_queries=list(loki.queries),
        )

    def write_results(
        self, summary: MetricsSummary, outcomes: list[CaseOutcome]
    ) -> None:
        self.RESULTS.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        res_path = self.RESULTS / f"{self._mode}-{timestamp}.json"
        payload = {
            "mode": self._mode,
            "summary": asdict(summary),
            "cases": [asdict(o) for o in outcomes],
        }
        res_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {res_path}")

        print(f"\n{format_summary(summary)}")
        if summary.passed < summary.total:
            print("Failed cases:")
            for outcome in outcomes:
                if outcome.failures:
                    print(f"  - {outcome.case_id}: {outcome.failures}")
