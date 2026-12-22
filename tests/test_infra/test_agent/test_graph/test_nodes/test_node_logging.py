import importlib
import json

import pytest
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.graph.nodes.confirm import confirm
from heimdall.infrastructure.agent.graph.nodes.diagnose import diagnose
from heimdall.infrastructure.agent.graph.nodes.execute import execute
from heimdall.infrastructure.agent.graph.nodes.verify import verify
from heimdall.infrastructure.agent.graph.state import GraphState
from heimdall.infrastructure.agent.llms import FakeChatModel
from langchain_core.messages import AIMessage
from tests.support import FakeDocker, RecordingLogger


def _base_state(**overrides: object) -> GraphState:
    state: GraphState = {
        "question": "что с gitea?",
        "documents": [],
        "messages": [],
        "hypothesis": None,
        "confidence": None,
        "investigate_rounds": 0,
        "proposed_action": None,
        "human_decision": None,
        "execution_result": None,
        "report": None,
        "investigation_notes": None,
        "investigate_gained_observations": False,
        "question_kind": None,
        "runbooks": [],
        "_investigate_obs_before": 0,
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


@pytest.mark.asyncio
async def test_diagnose_logs_hypothesis_and_confidence() -> None:
    body = json.dumps(
        {
            "hypothesis": "gitea unhealthy",
            "confidence": 0.8,
            "unknown": "",
            "report": "Проблема в gitea.",
        },
        ensure_ascii=False,
    )
    logger = RecordingLogger()
    node = await diagnose.create(
        FakeChatModel(responses=[AIMessage(content=body)]),
        FakeEmbedder(),
        logger,
    )
    await node(_base_state())
    assert any(
        "diagnose" in line and "0.8" in line and "gitea unhealthy" in line
        for line in logger.lines
    )


@pytest.mark.asyncio
async def test_execute_logs_restart_result() -> None:
    docker = FakeDocker()
    logger = RecordingLogger()
    node = execute(docker, logger)
    await node(
        _base_state(
            human_decision="yes",
            proposed_action={
                "tool": "restart",
                "target": "gitea",
                "reason": "down",
                "risk": "low",
            },
        )
    )
    assert docker.restart_calls == ["gitea"]
    assert any(
        "execute" in line and "gitea" in line and "ok=True" in line
        for line in logger.lines
    )


@pytest.mark.asyncio
async def test_verify_logs_target() -> None:
    body = "После рестарта gitea healthy."
    logger = RecordingLogger()
    node = verify(
        FakeChatModel(responses=[AIMessage(content=body)]),
        FakeDocker(),
        logger,
    )
    await node(
        _base_state(
            proposed_action={
                "tool": "restart",
                "target": "gitea",
                "reason": "down",
                "risk": "low",
            },
            execution_result={"ok": True, "summary": "restarted"},
        )
    )
    assert any("verify" in line and "gitea" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_confirm_logs_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = RecordingLogger()
    node = confirm(logger)
    confirm_mod = importlib.import_module(
        "heimdall.infrastructure.agent.graph.nodes.confirm"
    )

    def _interrupt(_value: object) -> str:
        return "yes"

    monkeypatch.setattr(confirm_mod, "interrupt", _interrupt)
    update = await node(
        _base_state(
            proposed_action={
                "tool": "restart",
                "target": "gitea",
                "reason": "down",
                "risk": "low",
            },
            report="Нужен рестарт.",
        )
    )
    assert update["human_decision"] == "yes"
    assert any("confirm decision=yes" in line for line in logger.lines)
