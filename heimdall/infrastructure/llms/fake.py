from typing import Any, Self

from langchain_core.language_models import FakeMessagesListChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import Field, PrivateAttr


class FakeChatModel(FakeMessagesListChatModel):
    calls: list[dict[str, Any]] = Field(default_factory=list)
    _bound_tools: Any = PrivateAttr(default=None)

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
    ) -> AIMessage:
        stored = list(input) if isinstance(input, list) else input
        self.calls.append({"messages": stored, "tools": self._bound_tools})
        result = await super().ainvoke(input, config=config, stop=stop, **kwargs)
        self._bound_tools = None
        return result
