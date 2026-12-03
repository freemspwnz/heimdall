import yaml
from langgraph.types import Command
from .scoring import score
from .script import script_to_turns
from heimdall.infrastructure.llms.fake import FakeChatModel
from tests.graph.test_graph import make_graph, FakeDocker, FakeLoki, FakeVictoriaMetrics
from pathlib import Path
CASES = Path(__file__).parent / "cases"

class EvalsRunner:
    def __init__(self) -> None:
        pass

    async def run(self) -> None:
        for path in sorted(CASES.glob("*.yaml")):
            case = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not case:
                continue
            state = await self.run_case(case)
            failures = score(state, case["expect"])
            assert not failures, (case["id"], failures, state)
            print(f"\nPASS {case['id']}")

    async def run_case(self, case: dict) -> dict:
        chat = FakeChatModel(responses=script_to_turns(case["script"]))
        graph = await make_graph(chat, docker=FakeDocker(), loki=FakeLoki(), vm=FakeVictoriaMetrics())
        cfg = {"configurable": {"thread_id": case["id"]}}
        expect = case["expect"]

        result = await graph.ainvoke({"question": case["question"]}, cfg)

        if expect.get("interrupt"):
            assert result.get("__interrupt__"), (case["id"], "no interrupt")
            decision = "yes" if expect.get("human_decision", "yes") == "yes" else "no"
            result = await graph.ainvoke(Command(resume=decision), cfg)

        return result
