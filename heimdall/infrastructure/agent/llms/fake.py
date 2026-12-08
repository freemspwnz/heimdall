import json
from typing import Any, Self

from langchain_core.language_models import FakeMessagesListChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, PrivateAttr


class FakeChatModel(FakeMessagesListChatModel):
    calls: list[dict[str, Any]] = Field(default_factory=list)
    _bound_tools: Any = PrivateAttr(default=None)
    _structured_schema: Any = PrivateAttr(default=None)
    _structured_include_raw: bool = PrivateAttr(default=False)

    def __init__(
        self, responses: list[BaseMessage] | None = None, **kwargs: Any
    ) -> None:
        if responses is not None:
            kwargs["responses"] = responses
        super().__init__(**kwargs)

    @property
    def model_name(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Self:
        self._bound_tools = tools
        return self

    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        stored = list(input) if isinstance(input, list) else input
        self.calls.append({"messages": stored, "tools": self._bound_tools})
        result = await super().ainvoke(input, config=config, stop=stop, **kwargs)
        schema = self._structured_schema
        include_raw = self._structured_include_raw
        self._structured_schema = None
        self._structured_include_raw = False
        self._bound_tools = None
        if schema is None:
            return result
        raw = (
            result.content
            if isinstance(result.content, str)
            else str(result.content or "")
        )
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            parsed = schema.model_validate_json(raw)
        else:
            parsed = json.loads(raw)
        if include_raw:
            return {"raw": result, "parsed": parsed, "parsing_error": None}
        return parsed

    def with_structured_output(
        self,
        schema: Any,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Self:
        self._structured_schema = schema
        self._structured_include_raw = include_raw
        return self
