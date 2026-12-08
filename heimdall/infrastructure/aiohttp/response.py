from collections.abc import AsyncIterator

import aiohttp


class AiohttpResponse:
    __slots__ = ("_resp",)

    def __init__(self, resp: aiohttp.ClientResponse) -> None:
        self._resp = resp

    @property
    def status(self) -> int:
        return self._resp.status

    @property
    def reason(self) -> str | None:
        return self._resp.reason

    async def text(self) -> str:
        return await self._resp.text()

    async def read(self) -> bytes:
        return await self._resp.read()

    async def json(self, *, content_type: str | None = "application/json") -> object:
        return await self._resp.json(content_type=content_type)

    def raise_for_status(self) -> None:
        self._resp.raise_for_status()

    def aiter_bytes(self) -> AsyncIterator[bytes]:
        return self._resp.content.iter_any()
