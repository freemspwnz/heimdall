import pytest
from heimdall.infrastructure.agent.graph.context import investigate_context
from heimdall.infrastructure.agent.graph.edges import after_diagnose
from heimdall.infrastructure.agent.graph.nodes.investigate import investigate
from heimdall.infrastructure.agent.graph.state import GraphState
from heimdall.infrastructure.agent.llms import FakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from tests.support import RecordingLogger, SilentLogger, tool_call


def _base_state(**overrides: object) -> GraphState:
    state: GraphState = {
        "question": "какие сервисы видишь?",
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
async def test_investigate_saves_final_text_without_tools() -> None:
    chat = FakeChatModel(
        responses=[AIMessage(content="Вижу сервисы в метриках и логах.")]
    )
    logger = RecordingLogger()
    node = investigate(chat, [], logger)
    update = await node(_base_state())
    assert update["investigation_notes"] == "Вижу сервисы в метриках и логах."
    assert update["investigate_gained_observations"] is False
    assert update["investigate_rounds"] == 1
    assert any(
        "investigate done" in line and "rounds=1" in line and "gained=False" in line
        for line in logger.lines
    )


@pytest.mark.asyncio
async def test_investigate_marks_gained_when_tool_messages_exist() -> None:
    call = tool_call("docker_ps")
    chat = FakeChatModel(responses=[AIMessage(content="Список контейнеров снят.")])
    node = investigate(chat, [], SilentLogger())
    update = await node(
        _base_state(
            messages=[
                AIMessage(content="", tool_calls=[call]),
                ToolMessage(
                    content="ok",
                    tool_call_id=call["id"],
                    name="docker_ps",
                ),
            ],
            _investigate_obs_before=0,
        )
    )
    assert update["investigate_gained_observations"] is True
    assert update["investigation_notes"] == "Список контейнеров снят."


@pytest.mark.asyncio
async def test_investigate_appends_notes_across_rounds() -> None:
    chat = FakeChatModel(responses=[AIMessage(content="Второй проход.")])
    node = investigate(chat, [], SilentLogger())
    update = await node(
        _base_state(investigation_notes="Первый проход.", investigate_rounds=1)
    )
    assert update["investigation_notes"] == "Первый проход.\n\nВторой проход."


@pytest.mark.asyncio
async def test_investigate_keeps_notes_when_final_content_empty() -> None:
    chat = FakeChatModel(responses=[AIMessage(content="")])
    node = investigate(chat, [], SilentLogger())
    update = await node(_base_state(investigation_notes="Уже было."))
    assert "investigation_notes" not in update
    assert update["investigate_gained_observations"] is False


@pytest.mark.asyncio
async def test_investigate_logs_tool_names() -> None:
    call = tool_call("docker_ps")
    chat = FakeChatModel(responses=[AIMessage(content="", tool_calls=[call])])
    logger = RecordingLogger()
    node = investigate(chat, [], logger)
    await node(_base_state())
    assert any(
        "investigate tools=" in line and "docker_ps" in line
        for line in logger.debug_lines
    )


def test_context_includes_investigation_notes() -> None:
    text = investigate_context(
        _base_state(investigation_notes="Краткий итог без tools."),
    )
    assert "Заметки расследования:" in text
    assert "Краткий итог без tools." in text


def test_context_omits_notes_section_when_empty() -> None:
    text = investigate_context(_base_state(investigation_notes=None))
    assert "Заметки расследования:" not in text


def test_after_diagnose_skips_retry_when_notes_without_new_facts() -> None:
    route = after_diagnose(
        _base_state(
            confidence=0.1,
            investigate_rounds=1,
            investigation_notes="Вижу сервисы без docker.",
            investigate_gained_observations=False,
        )
    )
    assert route == "propose"


def test_after_diagnose_retries_when_gained_observations() -> None:
    route = after_diagnose(
        _base_state(
            confidence=0.1,
            investigate_rounds=1,
            investigation_notes="Частичные факты.",
            investigate_gained_observations=True,
        )
    )
    assert route == "investigate"


def test_after_diagnose_retries_when_notes_empty_and_no_gain() -> None:
    route = after_diagnose(
        _base_state(
            confidence=0.1,
            investigate_rounds=1,
            investigation_notes=None,
            investigate_gained_observations=False,
        )
    )
    assert route == "investigate"


def test_serialize_tool_turns_splits_parallel_calls() -> None:
    calls = [
        tool_call("docker_inspect", container="postgres"),
        tool_call("loki_query", container="postgres"),
    ]
    calls[0]["id"] = "preflight-1"
    calls[1]["id"] = "preflight-2"
    raw = [
        AIMessage(content="", tool_calls=calls),
        ToolMessage(content="a", tool_call_id="preflight-1", name="docker_inspect"),
        ToolMessage(content="b", tool_call_id="preflight-2", name="loki_query"),
    ]

    out = investigate._serialize_tool_turns(raw)

    assert len(out) == 4
    assert isinstance(out[0], AIMessage) and len(out[0].tool_calls or []) == 1
    assert out[0].tool_calls[0]["id"] == "preflight-1"
    assert isinstance(out[1], ToolMessage) and out[1].tool_call_id == "preflight-1"
    assert out[2].tool_calls[0]["id"] == "preflight-2"
    assert out[3].tool_call_id == "preflight-2"
    assert investigate._serialize_tool_turns(out) == out
