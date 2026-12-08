from unittest.mock import AsyncMock, MagicMock

import pytest
from heimdall.application.exceptions import ChatUnavailable, EmbeddingsUnavailable
from heimdall.infrastructure.agent.embedders import GigaChatEmbedder, RAGFakeEmbedder
from heimdall.infrastructure.agent.embedders.gigachat import build_giga_embedder
from heimdall.infrastructure.agent.llms import (
    FakeChatModel,
    GigaChatChatModel,
    build_giga_chat,
)
from heimdall.infrastructure.settings import Settings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_gigachat import GigaChat, GigaChatEmbeddings
from pydantic import BaseModel
from tests.support import RecordingLogger, SilentLogger, tool_call


class _ReportOut(BaseModel):
    report: str


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "gigachat_credentials": "dGVzdA==",
        "postgres_dsn": "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall",
        "_env_file": None,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def _tool(name: str) -> MagicMock:
    tool = MagicMock()
    tool.name = name
    return tool


@pytest.mark.asyncio
async def test_fake_chat_model_pops_tool_calls_then_content() -> None:
    inspect = tool_call("docker_inspect", name="postgres")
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


@pytest.mark.asyncio
async def test_fake_embedder_keyword_bag_of_words() -> None:
    embedder = RAGFakeEmbedder()
    vectors = await embedder.aembed_documents(["Restart postgres now", "jellyfin"])
    assert vectors[0][0] == 1.0  # postgres
    assert vectors[0][8] == 1.0  # restart
    assert vectors[1][7] == 1.0  # jellyfin
    assert vectors[1][0] == 0.0


@pytest.mark.asyncio
async def test_gigachat_chat_logs_request_and_response() -> None:
    inner = MagicMock()
    inner.model = "GigaChat-3-Ultra"
    bound = MagicMock()
    bound.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="контейнер\nжив",
            tool_calls=[
                {
                    "name": "docker_inspect",
                    "args": {"name": "postgres"},
                    "id": "1",
                    "type": "tool_call",
                }
            ],
        )
    )
    inner.bind_tools = MagicMock(return_value=bound)
    recorded = RecordingLogger()
    model = GigaChatChatModel(inner, recorded)

    await model.bind_tools([_tool("docker_inspect")]).ainvoke(
        [HumanMessage(content="как дела")],
        config={"tags": ["investigate"], "metadata": {"node": "investigate"}},
    )

    assert recorded.lines[0] == (
        "model request node=investigate model=GigaChat-3-Ultra "
        "messages=1 roles=human tools=docker_inspect"
    )
    assert recorded.lines[1] == (
        'model response tool_calls=docker_inspect({"name": "postgres"}) '
        "content=контейнер жив"
    )


@pytest.mark.asyncio
async def test_diagnose_logs_full_content_and_investigate_truncates() -> None:
    body = "А" * 180 + "\nхвост"
    inner = MagicMock()
    inner.model = "GigaChat-3-Ultra"
    inner.ainvoke = AsyncMock(return_value=AIMessage(content=body))
    recorded = RecordingLogger()
    model = GigaChatChatModel(inner, recorded)

    await model.ainvoke(
        [HumanMessage(content="q")],
        config={"metadata": {"node": "diagnose"}},
    )
    await model.ainvoke(
        [HumanMessage(content="q")],
        config={"metadata": {"node": "answer"}},
    )
    await model.ainvoke(
        [HumanMessage(content="q")],
        config={"metadata": {"node": "investigate"}},
    )

    flat = "А" * 180 + " хвост"
    assert recorded.lines[1] == f"model response tool_calls= content={flat}"
    assert recorded.lines[3] == f"model response tool_calls= content={flat}"
    assert recorded.lines[5] == ("model response tool_calls= content=" + flat[:160])


@pytest.mark.asyncio
async def test_gigachat_chat_logs_failure_and_reraises() -> None:
    inner = MagicMock()
    inner.model = "GigaChat-3-Ultra"
    inner.ainvoke = AsyncMock(side_effect=RuntimeError("busy"))
    recorded = RecordingLogger()
    model = GigaChatChatModel(inner, recorded)
    with pytest.raises(ChatUnavailable, match="busy"):
        await model.ainvoke([HumanMessage(content="q")])
    assert recorded.lines[-1] == "model call failed model=GigaChat-3-Ultra"


@pytest.mark.asyncio
async def test_gigachat_with_structured_output_logs_and_returns_model() -> None:
    inner = MagicMock()
    inner.model = "GigaChat-3-Ultra"
    structured = MagicMock()
    structured.ainvoke = AsyncMock(return_value=_ReportOut(report="ок"))
    inner.with_structured_output = MagicMock(return_value=structured)
    recorded = RecordingLogger()
    model = GigaChatChatModel(inner, recorded)

    got = await model.with_structured_output(_ReportOut, method="json_schema").ainvoke(
        [HumanMessage(content="q")],
        config={"metadata": {"node": "diagnose"}},
    )

    assert got == _ReportOut(report="ок")
    inner.with_structured_output.assert_called_once_with(
        _ReportOut, include_raw=False, method="json_schema"
    )
    assert recorded.lines[0].startswith(
        "model request node=diagnose model=GigaChat-3-Ultra "
    )
    assert recorded.lines[1] == ('model response tool_calls= content={"report":"ок"}')


@pytest.mark.asyncio
async def test_gigachat_with_structured_output_include_raw_logs_parsed() -> None:
    inner = MagicMock()
    inner.model = "GigaChat-3-Ultra"
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value={
            "raw": AIMessage(content='{"report": "x"}'),
            "parsed": _ReportOut(report="x"),
            "parsing_error": None,
        }
    )
    inner.with_structured_output = MagicMock(return_value=structured)
    recorded = RecordingLogger()
    model = GigaChatChatModel(inner, recorded)

    got = await model.with_structured_output(_ReportOut, include_raw=True).ainvoke(
        [HumanMessage(content="q")],
        config={"metadata": {"node": "propose"}},
    )

    assert got["parsed"] == _ReportOut(report="x")
    inner.with_structured_output.assert_called_once_with(_ReportOut, include_raw=True)
    assert recorded.lines[1] == ('model response tool_calls= content={"report":"x"}')


@pytest.mark.asyncio
async def test_gigachat_embedder_documents_and_query() -> None:
    embeddings = MagicMock()
    embeddings.aembed_documents = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
    embeddings.aembed_query = AsyncMock(return_value=[0.5, 0.6])
    embedder = GigaChatEmbedder(embeddings, SilentLogger())

    assert await embedder.aembed_documents(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    embeddings.aembed_documents.assert_awaited_once_with(["a", "b"])

    assert await embedder.aembed_query("q") == [0.5, 0.6]
    embeddings.aembed_query.assert_awaited_once_with("q")


@pytest.mark.asyncio
async def test_gigachat_embedder_empty_short_circuits() -> None:
    embeddings = MagicMock()
    embeddings.aembed_documents = AsyncMock()
    embedder = GigaChatEmbedder(embeddings, SilentLogger())
    assert await embedder.aembed_documents([]) == []
    embeddings.aembed_documents.assert_not_called()


@pytest.mark.asyncio
async def test_gigachat_embedder_wraps_errors() -> None:
    embeddings = MagicMock()
    embeddings.aembed_documents = AsyncMock(side_effect=RuntimeError("boom"))
    embedder = GigaChatEmbedder(embeddings, SilentLogger())
    with pytest.raises(EmbeddingsUnavailable, match="boom"):
        await embedder.aembed_documents(["x"])


def test_build_giga_chat_wires_settings() -> None:
    settings = _settings(gigachat_verify_ssl=False)
    model = build_giga_chat(settings, RecordingLogger())
    assert isinstance(model, GigaChatChatModel)
    assert isinstance(model._chat, GigaChat)
    assert model._chat.credentials == settings.gigachat_credentials
    assert model._chat.base_url == settings.gigachat_base_url
    assert model._chat.model == settings.gigachat_chat_model
    assert model._chat.scope == settings.gigachat_scope
    assert model._chat.verify_ssl_certs is False


def test_build_giga_embedder_wires_settings() -> None:
    settings = _settings(
        gigachat_verify_ssl=False,
        gigachat_embedder_model="Embeddings-2",
    )
    embedder = build_giga_embedder(settings, SilentLogger())
    assert isinstance(embedder, GigaChatEmbedder)
    assert isinstance(embedder._embeddings, GigaChatEmbeddings)
    assert embedder._embeddings.credentials == settings.gigachat_credentials
    assert embedder._embeddings.base_url == settings.gigachat_base_url
    assert embedder._embeddings.model == settings.gigachat_embedder_model
    assert embedder._embeddings.verify_ssl_certs is False
