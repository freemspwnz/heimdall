from typing import Any, Protocol


class ChatModel(Protocol):
    @property
    def model_name(self) -> str: ...

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any: ...

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any: ...

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Any: ...
