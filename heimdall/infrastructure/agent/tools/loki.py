import json
import time

from heimdall.application.protocols import HttpClient, Logger

from ...constants import MAX_OBSERVATION_CHARS, MAX_OBSERVATION_LINES
from .results import LokiQueryResult
from .utils import guard, http_fail, log_tool, timeout

_QUERY_LIMIT = MAX_OBSERVATION_LINES
_LABEL_KEYS = ("container_name", "container", "service")


class Loki:
    _QUERY_PATH = "/loki/api/v1/query_range"

    def __init__(self, base_url: str, http: HttpClient, logger: Logger) -> None:
        self._base_url = base_url.rstrip("/")
        self._http = http
        self._logger = logger.bind(module=self.__class__.__name__)

    async def query(
        self,
        container: str,
        filter: str = "",
        since: str = "15m",
    ) -> LokiQueryResult:
        logql = self._build_logql(container, filter)

        async def _run() -> LokiQueryResult:
            url = f"{self._base_url}{self._QUERY_PATH}"
            end = time.time()
            start = end - self._since_seconds(since)
            params = {
                "query": logql,
                "start": str(int(start * 1_000_000_000)),
                "end": str(int(end * 1_000_000_000)),
                "limit": str(_QUERY_LIMIT),
                "direction": "backward",
            }
            async with self._http.get(url, params=params, timeout=timeout()) as resp:
                text = await resp.text()
                if resp.status != 200:
                    return http_fail(
                        LokiQueryResult,
                        resp.status,
                        text,
                        container=container,
                        filter=filter,
                        since=since,
                        query=logql,
                    )
                try:
                    parsed: object = json.loads(text)
                except json.JSONDecodeError as exc:
                    return LokiQueryResult(
                        ok=False,
                        container=container,
                        filter=filter,
                        since=since,
                        query=logql,
                        error=str(exc),
                    )

                lines_list, stream_count = self._flatten_log_lines(parsed)
                if not lines_list:
                    return LokiQueryResult(
                        ok=True,
                        container=container,
                        filter=filter,
                        since=since,
                        query=logql,
                        summary=f"no streams ({container}, since={since})",
                        stream_count=stream_count,
                    )

                lines = self._tail_window(lines_list)
                return LokiQueryResult(
                    ok=True,
                    container=container,
                    filter=filter,
                    since=since,
                    query=logql,
                    summary=(
                        f"{container}: {len(lines_list)} lines, {stream_count} streams"
                    ),
                    lines=lines,
                    stream_count=stream_count,
                )

        result = await guard(LokiQueryResult, _run)
        log_tool(
            self._logger,
            "loki_query",
            result,
            container=container,
            filter=filter,
            since=since,
        )
        return result

    @staticmethod
    def _build_logql(container: str, filter: str = "") -> str:
        # экранируем " в имени
        safe = container.replace("\\", "\\\\").replace('"', '\\"')
        selector = f'{{container_name="{safe}"}}'
        extra = filter.strip()
        if not extra:
            return selector
        return f"{selector} {extra}"

    @staticmethod
    def _since_seconds(since: str) -> float:
        if len(since) < 2:
            return 15 * 60
        unit = since[-1]
        try:
            amount = float(since[:-1])
        except ValueError:
            return 15 * 60
        multipliers = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
        return amount * multipliers.get(unit, 60.0)

    @staticmethod
    def _entry_ts(raw: object) -> int:
        if isinstance(raw, bool):
            return 0
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str) and raw.isdigit():
            return int(raw)
        return 0

    @staticmethod
    def _stream_prefix(stream: dict[str, object]) -> str:
        labels = stream.get("stream")
        if not isinstance(labels, dict):
            return ""
        for key in _LABEL_KEYS:
            value = labels.get(key)
            if isinstance(value, str) and value:
                return f"{key}={value} "
        return ""

    def _flatten_log_lines(self, payload: object) -> tuple[list[str], int]:
        if not isinstance(payload, dict):
            return [], 0
        data = payload.get("data")
        if not isinstance(data, dict):
            return [], 0
        result = data.get("result")
        if not isinstance(result, list):
            return [], 0

        entries: list[tuple[int, str]] = []
        stream_count = 0
        for stream in result:
            if not isinstance(stream, dict):
                continue
            values = stream.get("values")
            if not isinstance(values, list):
                continue
            stream_count += 1
            prefix = self._stream_prefix(stream)
            for pair in values:
                if (
                    isinstance(pair, list)
                    and len(pair) >= 2
                    and isinstance(pair[1], str)
                ):
                    entries.append((self._entry_ts(pair[0]), f"{prefix}{pair[1]}"))
        entries.sort(key=lambda item: item[0])
        return [line for _, line in entries], stream_count

    @staticmethod
    def _tail_window(lines: list[str]) -> str:
        window = lines[-MAX_OBSERVATION_LINES:]
        text = "\n".join(window)
        if len(text) > MAX_OBSERVATION_CHARS:
            text = text[-MAX_OBSERVATION_CHARS:]
        return text
