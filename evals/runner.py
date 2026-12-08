from pathlib import Path
import yaml
from langgraph.types import Command

from heimdall.infrastructure.llms import FakeChatModel

from .fakes import make_graph, FakeDocker, FakeLoki, FakeVictoriaMetrics
from .scoring import score
from .script import script_to_turns
from .types import CaseResult


CASES = Path(__file__).parent / "cases"

class EvalsRunner:
    def __init__(self) -> None:
        pass

    async def run(self) -> None:
        failed: list[tuple[str, list[str]]] = []
        passed = 0
        for path in sorted(CASES.glob("*.yaml")):
            case = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not case:
                continue
            result = await self.run_case(case)
            failures = score(result, case["expect"])
            if failures:
                failed.append((case["id"], failures))
                print(f"FAIL {case['id']}: {failures}")
            else:
                passed += 1
                print(f"PASS {case['id']}")
        print(f"\n{passed} passed, {len(failed)} failed, {passed + len(failed)} total")
        assert not failed

    async def run_case(self, case: dict) -> CaseResult:
        fx = case.get("fixtures") or {}
        docker = FakeDocker(**(fx.get("docker") or {}))
        loki = FakeLoki(**(fx.get("loki") or {}))
        vm = FakeVictoriaMetrics(**(fx.get("vm") or {}))
        
        chat = FakeChatModel(responses=script_to_turns(case["script"]))
        graph = await make_graph(chat, docker=docker, loki=loki, vm=vm)
        cfg = {"configurable": {"thread_id": case["id"]}}
        expect = case["expect"]

        state = await graph.ainvoke({"question": case["question"]}, cfg)

        if expect.get("interrupt"):
            assert state.get("__interrupt__"), (case["id"], "no interrupt")
            decision = "yes" if expect.get("human_decision", "yes") == "yes" else "no"
            state = await graph.ainvoke(Command(resume=decision), cfg)
        
        return CaseResult(
            state=dict(state),
            restart_calls=list(docker.restart_calls),
            inspect_calls=list(docker.inspect_calls),
            loki_queries=list(loki.queries),
        )
