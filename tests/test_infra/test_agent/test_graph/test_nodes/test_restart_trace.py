import json

import pytest
from heimdall.infrastructure.agent.embedders import FakeEmbedder
from heimdall.infrastructure.agent.graph.nodes.propose import propose
from heimdall.infrastructure.agent.graph.state import GraphState
from heimdall.infrastructure.agent.llms import FakeChatModel
from heimdall.infrastructure.agent.tools.results import DockerInspectResult
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from tests.support import RecordingLogger, SilentLogger


def _inspect_messages(
    target: str,
    *,
    status: str = "exited",
    health: str | None = None,
    ok: bool = True,
    call_id: str = "c1",
) -> list[BaseMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "docker_inspect",
                    "args": {"container": target},
                    "id": call_id,
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content="ok",
            tool_call_id=call_id,
            name="docker_inspect",
            artifact=DockerInspectResult(
                ok=ok,
                container=target,
                status=status,
                health=health,
                error=None if ok else "timeout",
            ),
        ),
    ]


def _logs_messages(target: str) -> list[BaseMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "docker_logs",
                    "args": {"container": target},
                    "id": "logs-1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content="FATAL: out of memory",
            tool_call_id="logs-1",
            name="docker_logs",
        ),
    ]


def _state(messages: list[BaseMessage]) -> GraphState:
    return {
        "question": "what about gitea",
        "documents": [],
        "messages": messages,
        "hypothesis": None,
        "confidence": 0.9,
        "investigate_rounds": 1,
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


async def _propose(
    messages: list[BaseMessage],
    *,
    target: str = "gitea",
) -> dict[str, object]:
    body = json.dumps(
        {
            "action": {
                "tool": "restart",
                "target": target,
                "reason": "контейнер упал",
                "risk": "простой",
            },
            "report": "Нужен рестарт.",
        },
        ensure_ascii=False,
    )
    node = await propose.create(
        FakeChatModel(responses=[AIMessage(content=body)]),
        FakeEmbedder(),
        SilentLogger(),
    )
    return await node(_state(messages))


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["exited", "dead", "restarting"])
async def test_restart_stands_when_inspect_shows_the_process_down(
    status: str,
) -> None:
    update = await _propose(_inspect_messages("gitea", status=status))
    action = update["proposed_action"]
    assert isinstance(action, dict)
    assert action["target"] == "gitea"


@pytest.mark.asyncio
async def test_restart_stands_when_health_is_unhealthy() -> None:
    update = await _propose(
        _inspect_messages("gitea", status="running", health="unhealthy")
    )
    assert update["proposed_action"] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages",
    [
        [],
        _inspect_messages("gitea", status="running", health=None),
        _inspect_messages("gitea", status="running", health="healthy"),
        _inspect_messages("gitea", status="exited", ok=False),
        _inspect_messages("postgres", status="exited"),
        _logs_messages("gitea"),
        [
            *_inspect_messages("gitea", status="exited", call_id="c1"),
            *_inspect_messages("gitea", status="running", health=None, call_id="c2"),
        ],
    ],
)
async def test_restart_is_dropped_without_a_down_inspect(
    messages: list[BaseMessage],
) -> None:
    update = await _propose(messages)
    assert update["proposed_action"] is None
    report = update["report"]
    assert isinstance(report, str)
    assert report.startswith("Нужен рестарт.")


@pytest.mark.asyncio
async def test_later_inspect_of_the_same_container_wins() -> None:
    update = await _propose(
        [
            *_inspect_messages("gitea", status="running", call_id="c1"),
            *_inspect_messages("gitea", status="exited", call_id="c2"),
        ]
    )
    assert update["proposed_action"] is not None


@pytest.mark.asyncio
async def test_any_container_outside_never_restart_can_be_proposed() -> None:
    update = await _propose(
        _inspect_messages("jellyfin", status="exited"), target="jellyfin"
    )
    action = update["proposed_action"]
    assert isinstance(action, dict)
    assert action["target"] == "jellyfin"


@pytest.mark.asyncio
async def test_forbidden_target_is_dropped_even_when_inspect_is_down() -> None:
    update = await _propose(
        _inspect_messages("postgres", status="exited"), target="postgres"
    )
    assert update["proposed_action"] is None


@pytest.mark.asyncio
async def test_propose_logs_action_when_restart_stands() -> None:
    body = json.dumps(
        {
            "action": {
                "tool": "restart",
                "target": "gitea",
                "reason": "контейнер упал",
                "risk": "простой",
            },
            "report": "Нужен рестарт.",
        },
        ensure_ascii=False,
    )
    logger = RecordingLogger()
    node = await propose.create(
        FakeChatModel(responses=[AIMessage(content=body)]),
        FakeEmbedder(),
        logger,
    )
    await node(_state(_inspect_messages("gitea", status="exited")))
    assert any("propose action" in line and "gitea" in line for line in logger.lines)


@pytest.mark.asyncio
async def test_propose_logs_skip_when_not_down() -> None:
    body = json.dumps(
        {
            "action": {
                "tool": "restart",
                "target": "gitea",
                "reason": "ok",
                "risk": "low",
            },
            "report": "Всё хорошо.",
        },
        ensure_ascii=False,
    )
    logger = RecordingLogger()
    node = await propose.create(
        FakeChatModel(responses=[AIMessage(content=body)]),
        FakeEmbedder(),
        logger,
    )
    await node(_state(_inspect_messages("gitea", status="running", health="healthy")))
    assert any("propose skip" in line and "not_down" in line for line in logger.lines)
