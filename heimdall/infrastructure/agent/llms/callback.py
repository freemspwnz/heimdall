import json
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from heimdall.application.protocols import Logger


class ModelLogHandler(AsyncCallbackHandler):
    def __init__(self, model: str, logger: Logger) -> None:
        self._model = model
        self._logger = logger

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        batch = messages[0] if messages else []
        inv = kwargs.get("invocation_params") or {}
        tools = inv.get("tools") or []
        tool_names = ",".join(
            str(t.get("function", {}).get("name") or t.get("name") or "")
            for t in tools
            if isinstance(t, dict)
        )

        self._logger.info(
            "model request model={} messages={} roles={} tools={}",
            self._model,
            len(batch),
            ",".join(m.type for m in batch),
            tool_names,
        )

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        generation = response.generations[0][0] if response.generations else None
        message = generation.message if isinstance(generation, ChatGeneration) else None

        if isinstance(message, AIMessage):
            content = (
                message.content
                if isinstance(message.content, str)
                else str(message.content or "")
            )
            calls = ""
            if message.tool_calls:
                calls = ",".join(
                    f"{c['name']}({
                        json.dumps(c.get('args') or {}, ensure_ascii=False)
                    })"
                    for c in message.tool_calls
                )
            self._logger.info(
                "model response tool_calls={} content={}",
                calls,
                content.replace("\n", " "),
            )
            return

        text = str(getattr(generation, "text", "") or "")
        self._logger.info(
            "model response tool_calls= content={}",
            text.replace("\n", " "),
        )

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._logger.exception("model call failed model={}", self._model)
