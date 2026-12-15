from unittest.mock import MagicMock

import pytest
from heimdall.infrastructure.agent.llms import FakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel
from tests.support import tool_call


class _ReportOut(BaseModel):
    report: str


def _tool(name: str) -> MagicMock:
    tool = MagicMock()
    tool.name = name
    return tool


@pytest.mark.asyncio
async def test_fake_chat_model_pops_tool_calls_then_content() -> None:
    inspect = tool_call("docker_inspect", container="postgres")
    tools = [_tool("docker_inspect")]
    model = FakeChatModel(
        responses=[
            AIMessage(content="", tool_calls=[inspect]),
            AIMessage(content="container is unhealthy"),
        ]
    )
    messages = [HumanMessage(content="What about postgres?")]
    bound = model.bind_tools(tools)
    first = await bound.ainvoke(messages)
    assert first.tool_calls == [inspect]
    second = await model.ainvoke(messages)
    assert second.content == "container is unhealthy"
    assert second.tool_calls == []
    assert model.calls[0]["tools"] == tools
    assert model.calls[1]["tools"] is None


@pytest.mark.asyncio
async def test_fake_chat_model_stores_message_list() -> None:
    model = FakeChatModel(responses=[AIMessage(content="ok")])
    assert model.model_name == "fake"
    messages = [HumanMessage(content="q")]
    await model.ainvoke(messages)
    messages.append(HumanMessage(content="later"))
    stored = model.calls[0]["messages"]
    assert isinstance(stored, list)
    assert len(stored) == 1
    assert stored[0].content == "q"


@pytest.mark.asyncio
async def test_fake_with_structured_output_parses_pydantic() -> None:
    model = FakeChatModel(responses=[AIMessage(content='{"report": "ок"}')])
    got = await model.with_structured_output(_ReportOut).ainvoke(
        [HumanMessage(content="q")]
    )
    assert got == _ReportOut(report="ок")


@pytest.mark.asyncio
async def test_fake_with_structured_output_include_raw_and_resets() -> None:
    model = FakeChatModel(
        responses=[
            AIMessage(content='{"report": "a"}'),
            AIMessage(content="plain"),
        ]
    )
    wrapped = await model.with_structured_output(_ReportOut, include_raw=True).ainvoke(
        [HumanMessage(content="q")]
    )
    assert isinstance(wrapped, dict)
    assert wrapped["parsed"] == _ReportOut(report="a")
    assert isinstance(wrapped["raw"], AIMessage)
    assert wrapped["parsing_error"] is None

    plain = await model.ainvoke([HumanMessage(content="q")])
    assert isinstance(plain, AIMessage)
    assert plain.content == "plain"
