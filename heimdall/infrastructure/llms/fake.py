from typing import Any, Self
from langchain_core.language_models import FakeMessagesListChatModel
from langchain_core.messages import BaseMessage
from pydantic import Field, PrivateAttr

class FakeChatModel(FakeMessagesListChatModel):
    calls: list[dict[str, Any]] = Field(default_factory=list)
    _bound_tools: Any = PrivateAttr(default=None)

    def __init__(self, responses: list | None = None, **kwargs: Any) -> None:
        if responses is not None:
            kwargs["responses"] = responses
        super().__init__(**kwargs)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Self:
        self._bound_tools = tools
        return self

    async def ainvoke(
        self,
        input: Any,
        config: Any = None,
        **kwargs: Any,
    ) -> BaseMessage:
        self.calls.append({"messages": input, "tools": self._bound_tools})
        result = await super().ainvoke(input, config=config, **kwargs)
        self._bound_tools = None
        return result
