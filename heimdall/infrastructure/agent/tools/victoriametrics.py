import json

from heimdall.application.protocols import HttpClient, Logger

from .results import MetricsQueryResult
from .utils import guard, http_fail, log_tool, timeout, truncate_payload


class VictoriaMetrics:
    _QUERY_PATH = "/api/v1/query"

    def __init__(self, base_url: str, http: HttpClient, logger: Logger) -> None:
        self._base_url = base_url.rstrip("/")
        self._http = http
        self._logger = logger.bind(module=self.__class__.__name__)

    async def query(self, query: str = "", job: str = "") -> MetricsQueryResult:
        metricsql = self._build_metricsql(query, job)
        if metricsql is None:
            result = MetricsQueryResult(
                ok=False,
                query="",
                job=job,
                error="нужен query и/или job",
            )
            log_tool(self._logger, "vm_query", result, query=query, job=job)
            return result

        async def _run() -> MetricsQueryResult:
            url = f"{self._base_url}{self._QUERY_PATH}"
            params = {"query": metricsql}
            async with self._http.get(url, params=params, timeout=timeout()) as resp:
                text = await resp.text()
                if resp.status != 200:
                    return http_fail(
                        MetricsQueryResult,
                        resp.status,
                        text,
                        query=metricsql,
                        job=job,
                    )
                try:
                    parsed: object = json.loads(text)
                except json.JSONDecodeError as exc:
                    return MetricsQueryResult(
                        ok=False,
                        query=metricsql,
                        job=job,
                        error=str(exc),
                    )
                lines = self._flatten_vector(parsed)
                if not lines:
                    return MetricsQueryResult(
                        ok=True,
                        query=metricsql,
                        job=job,
                        summary="no data",
                        series="",
                    )
                series = truncate_payload("\n".join(lines))
                return MetricsQueryResult(
                    ok=True,
                    query=metricsql,
                    job=job,
                    summary=f"{len(lines)} series",
                    series=series,
                )

        result = await guard(MetricsQueryResult, _run)
        log_tool(self._logger, "vm_query", result, query=query, job=job)
        return result

    @staticmethod
    def _build_metricsql(query: str, job: str) -> str | None:
        q = query.strip()
        j = job.strip()
        if not q and not j:
            return None
        if not j:
            return q
        safe = j.replace("\\", "\\\\").replace('"', '\\"')
        job_label = f'job="{safe}"'
        if not q:
            return f"{{{job_label}}}"
        if "{" in q:
            return q  # job игнорируем, если уже есть селектор
        return f"{q}{{{job_label}}}"

    @staticmethod
    def _format_metric(metric: object) -> str:
        if not isinstance(metric, dict):
            return ""
        name_raw = metric.get("__name__", "")
        name = name_raw if isinstance(name_raw, str) else ""
        labels: list[str] = []
        for key, value in metric.items():
            if key == "__name__":
                continue
            if isinstance(key, str) and isinstance(value, str):
                labels.append(f'{key}="{value}"')
        if labels:
            return f"{name}{{{','.join(labels)}}}"
        return name

    def _flatten_vector(self, payload: object) -> list[str]:
        if not isinstance(payload, dict):
            return []
        data = payload.get("data")
        if not isinstance(data, dict):
            return []
        result = data.get("result")
        if not isinstance(result, list):
            return []
        lines: list[str] = []
        for sample in result:
            if not isinstance(sample, dict):
                continue
            metric_line = self._format_metric(sample.get("metric"))
            value = sample.get("value")
            if isinstance(value, list) and len(value) >= 2:
                raw = value[1]
                value_str = raw if isinstance(raw, str) else str(raw)
                lines.append(f"{metric_line} = {value_str}")
        return lines
