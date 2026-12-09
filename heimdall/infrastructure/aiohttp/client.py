from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import aiohttp

from heimdall.application.exceptions import HttpError
from heimdall.application.protocols import Logger

from .response import AiohttpResponse


class AiohttpClient:
    def __init__(self, session: aiohttp.ClientSession, logger: Logger) -> None:
        self._session = session
        self._logger = logger.bind(module="http")

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: object | None = None,
    ) -> AbstractAsyncContextManager[AiohttpResponse]:
        return self._request(
            "GET",
            url,
            params=params,
            headers=headers,
            request_timeout=timeout,
        )

    def post(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        json: Mapping[str, object] | None = None,
        timeout: object | None = None,
    ) -> AbstractAsyncContextManager[AiohttpResponse]:
        return self._request(
            "POST",
            url,
            params=params,
            headers=headers,
            json=json,
            request_timeout=timeout,
        )

    @asynccontextmanager
    async def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        json: Mapping[str, object] | None = None,
        request_timeout: object | None = None,
    ) -> AsyncIterator[AiohttpResponse]:
        self._logger.debug("{} {}", method, url)
        try:
            async with self._session.request(
                method,
                url,
                params=params,
                headers=headers,
                json=json,
                timeout=request_timeout,  # type: ignore[arg-type]
            ) as resp:
                wrapped = AiohttpResponse(resp)
                level = "WARNING" if resp.status >= 400 else "DEBUG"
                self._logger.log(level, "{} {} -> {}", method, url, resp.status)
                yield wrapped
        except aiohttp.ClientError as exc:
            self._logger.exception("{} {} failed", method, url)
            raise HttpError(f"{method} {url} failed") from exc
