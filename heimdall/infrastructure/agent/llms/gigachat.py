import asyncio
from collections.abc import AsyncIterator
from typing import Any, override

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_gigachat import GigaChat
from pydantic import ConfigDict, PrivateAttr

from heimdall.application.protocols import Logger

from ...settings import WorkerSettings
from .callback import ModelLogHandler


class GigaChatModel(GigaChat):
    """GigaChat with a process-local concurrency gate on async calls."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    _semaphore: asyncio.Semaphore = PrivateAttr()

    def __init__(self, *, semaphore: asyncio.Semaphore, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._semaphore = semaphore

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        stream: bool | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        async with self._semaphore:
            return await super()._agenerate(
                messages, stop=stop, run_manager=run_manager, stream=stream, **kwargs
            )

    @override
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        async with self._semaphore:
            async for chunk in super()._astream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            ):
                yield chunk


def build_gigachat(
    settings: WorkerSettings,
    semaphore: asyncio.Semaphore,
    logger: Logger,
) -> GigaChatModel:
    return GigaChatModel(
        semaphore=semaphore,
        base_url=settings.gigachat_base_url,
        credentials=settings.gigachat_credentials,
        scope=settings.gigachat_scope,
        model=settings.gigachat_chat_model,
        verify_ssl_certs=settings.gigachat_verify_ssl,
        callbacks=[ModelLogHandler(settings.gigachat_chat_model, logger)],
    )
