from collections.abc import Awaitable, Callable

from heimdall.application.exceptions import HttpError
from heimdall.application.protocols import Logger
from heimdall.infrastructure.aiohttp import build_timeout

from ...constants import HTTP_TIMEOUT_SECONDS
from .results import ToolResult


def truncate_payload(text: str, max_lines: int = 100, max_chars: int = 4000) -> str:
    lines = text.splitlines()
    if len(lines) > max_lines:
        text = "\n".join(lines[:max_lines])
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def timeout(total: float | None = HTTP_TIMEOUT_SECONDS) -> object:
    return build_timeout(total=total)


def log_tool(
    logger: Logger,
    name: str,
    result: ToolResult,
    **fields: object,
) -> None:
    extras = " ".join(
        f"{key}={value}"
        for key, value in fields.items()
        if value is not None and value != ""
    )
    prefix = f"{name} {extras}".rstrip() if extras else name
    if result.ok:
        logger.info("{} ok {}", prefix, result.summary)
    else:
        logger.warning("{} failed {}", prefix, result.error or "unknown")


async def guard[T: ToolResult](
    result_type: type[T],
    run: Callable[[], Awaitable[T]],
) -> T:
    try:
        return await run()
    except TimeoutError as exc:
        return result_type(ok=False, error=str(exc) or "timeout")
    except HttpError as exc:
        return result_type(ok=False, error=str(exc))


def http_fail[T: ToolResult](
    result_type: type[T],
    status: int,
    body: str,
    **kwargs: object,
) -> T:
    return result_type(
        ok=False,
        error=f"{status} {truncate_payload(body)}",
        **kwargs,
    )
