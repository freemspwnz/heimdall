from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from langchain_gigachat import GigaChat
from pydantic import BaseModel

from heimdall.application.exceptions import ChatUnavailable
from heimdall.application.protocols import Logger

from ...settings import Settings

_FULL_CONTENT_NODES = frozenset({"diagnose", "propose", "answer"})


class GigaChatChatModel:
    def __init__(self, chat: GigaChat, logger: Logger) -> None:
        self._chat = chat
        self._logger = logger

    @property
    def model_name(self) -> str:
        return str(self._chat.model or "")

    def bind_tools(self, tools: Any, **kwargs: Any) -> _LoggedChat:
        return _LoggedChat(
            runnable=self._chat.bind_tools(tools, **kwargs),
            logger=self._logger,
            model=self.model_name,
            tools=tools,
        )

    async def ainvoke(
        self,
        input: Any,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        return await _LoggedChat(
            runnable=self._chat,
            logger=self._logger,
            model=self.model_name,
            tools=None,
        ).ainvoke(input, config=config, **kwargs)

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> _LoggedChat:
        return _LoggedChat(
            runnable=self._chat.with_structured_output(
                schema, include_raw=include_raw, **kwargs
            ),
            logger=self._logger,
            model=self.model_name,
            tools=None,
        )


class _LoggedChat:
    def __init__(
        self,
        *,
        runnable: Runnable[Any, Any],
        logger: Logger,
        model: str,
        tools: Any,
    ) -> None:
        self._runnable = runnable
        self._logger = logger
        self._model = model
        self._tools = tools

    async def ainvoke(
        self,
        input: Any,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        node = _node_from_config(config)
        messages = _as_messages(input)
        tool_names = _tool_names(self._tools)
        self._logger.info(
            "model request node={} model={} messages={} roles={} tools={}",
            node,
            self._model,
            len(messages),
            ",".join(message.type for message in messages),
            tool_names,
        )
        try:
            result = await self._runnable.ainvoke(input, config=config, **kwargs)
        except Exception as exc:
            self._logger.exception("model call failed model={}", self._model)
            raise ChatUnavailable(str(exc)) from exc

        if isinstance(result, AIMessage):
            content = _content_text(result)
            if node not in _FULL_CONTENT_NODES:
                content = content[:160]
            calls = ""
            if result.tool_calls:
                calls = ",".join(
                    f"{call['name']}({
                        json.dumps(call.get('args') or {}, ensure_ascii=False)
                    })"
                    for call in result.tool_calls
                )
            self._logger.info(
                "model response tool_calls={} content={}",
                calls,
                content.replace("\n", " "),
            )
            return result

        payload = self._structured_log_text(result)
        if node not in _FULL_CONTENT_NODES:
            payload = payload[:160]
        self._logger.info(
            "model response tool_calls= content={}",
            payload.replace("\n", " "),
        )
        return result

    @staticmethod
    def _structured_log_text(result: object) -> str:
        if isinstance(result, BaseModel):
            return result.model_dump_json(ensure_ascii=False)
        if isinstance(result, dict):
            # include_raw=True → {"raw", "parsed", "parsing_error"}
            if "parsed" in result or "raw" in result:
                parsed = result.get("parsed")
                if isinstance(parsed, BaseModel):
                    return parsed.model_dump_json(ensure_ascii=False)
                return json.dumps(
                    {
                        "parsed": parsed,
                        "parsing_error": str(result.get("parsing_error") or ""),
                    },
                    ensure_ascii=False,
                    default=str,
                )
            return json.dumps(result, ensure_ascii=False, default=str)
        return str(result)


def build_giga_chat(settings: Settings, logger: Logger) -> GigaChatChatModel:
    chat = GigaChat(
        base_url=settings.gigachat_base_url,
        credentials=settings.gigachat_credentials,
        scope=settings.gigachat_scope,
        model=settings.gigachat_chat_model,
        verify_ssl_certs=settings.gigachat_verify_ssl,
    )
    return GigaChatChatModel(chat, logger)


def _node_from_config(config: Any) -> str:
    if not isinstance(config, dict):
        return ""
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        node = metadata.get("node")
        if isinstance(node, str) and node:
            return node
    tags = config.get("tags")
    if isinstance(tags, list) and tags:
        first = tags[0]
        if isinstance(first, str):
            return first
    return ""


def _as_messages(input: Any) -> list[BaseMessage]:
    if isinstance(input, list):
        return [item for item in input if isinstance(item, BaseMessage)]
    if isinstance(input, BaseMessage):
        return [input]
    return []


def _tool_names(tools: Any) -> str:
    if tools is None:
        return ""
    if not isinstance(tools, list):
        return ""
    names: list[str] = []
    for tool in tools:
        name = getattr(tool, "name", None)
        if isinstance(name, str) and name:
            names.append(name)
    return ",".join(names)


def _content_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return str(content or "")
