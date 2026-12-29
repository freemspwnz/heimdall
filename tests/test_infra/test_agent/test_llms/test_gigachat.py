import asyncio
from uuid import uuid4

import pytest
from heimdall.infrastructure.agent.llms import build_gigachat
from heimdall.infrastructure.agent.llms.callback import ModelLogHandler
from heimdall.infrastructure.settings import WorkerSettings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, Generation, LLMResult
from langchain_gigachat import GigaChat
from tests.support import RecordingLogger


def _settings(**overrides: object) -> WorkerSettings:
    values: dict[str, object] = {
        "gigachat_credentials": "dGVzdA==",
        "postgres_dsn": "postgresql://heimdall:heimdall@127.0.0.1:5432/heimdall",
        "_env_file": None,
    }
    values.update(overrides)
    return WorkerSettings(**values)  # type: ignore[arg-type]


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


def test_build_gigachat_wires_settings() -> None:
    settings = _settings(gigachat_verify_ssl=False)
    model = build_gigachat(settings, asyncio.Semaphore(1), RecordingLogger())
    assert isinstance(model, GigaChat)
    assert model.credentials == settings.gigachat_credentials
    assert model.base_url == settings.gigachat_base_url
    assert model.model == settings.gigachat_chat_model
    assert model.scope == settings.gigachat_scope
    assert model.verify_ssl_certs is False
    assert any(isinstance(cb, ModelLogHandler) for cb in (model.callbacks or []))
