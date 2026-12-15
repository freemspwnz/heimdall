from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from heimdall.application.exceptions import EmbeddingsUnavailable
from heimdall.infrastructure.agent.embedders import GigaChatEmbedder, RAGFakeEmbedder
from heimdall.infrastructure.agent.embedders.gigachat import build_giga_embedder
from heimdall.infrastructure.agent.llms import FakeChatModel, build_gigachat
from heimdall.infrastructure.agent.llms.callback import ModelLogHandler
from heimdall.infrastructure.settings import Settings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, Generation, LLMResult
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


@pytest.mark.asyncio
async def test_fake_embedder_keyword_bag_of_words() -> None:
    embedder = RAGFakeEmbedder()
    vectors = await embedder.aembed_documents(["Restart postgres now", "jellyfin"])
    assert vectors[0][0] == 1.0  # postgres
    assert vectors[0][8] == 1.0  # restart
    assert vectors[1][7] == 1.0  # jellyfin
    assert vectors[1][0] == 0.0


@pytest.mark.asyncio
async def test_model_log_handler_logs_request_and_response() -> None:
    recorded = RecordingLogger()
    handler = ModelLogHandler("GigaChat-3-Ultra", recorded)
    run_id = uuid4()
    messages = [HumanMessage(content="как дела")]

    await handler.on_chat_model_start(
        {},
        [messages],
        run_id=run_id,
        invocation_params={
            "tools": [{"function": {"name": "docker_inspect"}}],
        },
    )
    await handler.on_llm_end(
        LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=AIMessage(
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
                ]
            ]
        ),
        run_id=run_id,
    )

    assert recorded.lines[0] == (
        "model request model=GigaChat-3-Ultra "
        "messages=1 roles=human tools=docker_inspect"
    )
    assert recorded.lines[1] == (
        'model response tool_calls=docker_inspect({"name": "postgres"}) '
        "content=контейнер жив"
    )


@pytest.mark.asyncio
async def test_model_log_handler_logs_failure() -> None:
    recorded = RecordingLogger()
    handler = ModelLogHandler("GigaChat-3-Ultra", recorded)
    await handler.on_llm_error(RuntimeError("busy"), run_id=uuid4())
    assert recorded.lines[-1] == "model call failed model=GigaChat-3-Ultra"


@pytest.mark.asyncio
async def test_model_log_handler_logs_plain_text_generation() -> None:
    recorded = RecordingLogger()
    handler = ModelLogHandler("GigaChat-3-Ultra", recorded)
    await handler.on_llm_end(
        LLMResult(generations=[[Generation(text="plain ok")]]),
        run_id=uuid4(),
    )
    assert recorded.lines[0] == "model response tool_calls= content=plain ok"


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


def test_build_gigachat_wires_settings() -> None:
    settings = _settings(gigachat_verify_ssl=False)
    model = build_gigachat(settings, RecordingLogger())
    assert isinstance(model, GigaChat)
    assert model.credentials == settings.gigachat_credentials
    assert model.base_url == settings.gigachat_base_url
    assert model.model == settings.gigachat_chat_model
    assert model.scope == settings.gigachat_scope
    assert model.verify_ssl_certs is False
    assert any(isinstance(cb, ModelLogHandler) for cb in (model.callbacks or []))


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
