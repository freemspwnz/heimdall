import json

from heimdall.application.exceptions import HttpError
from heimdall.application.protocols import HttpClient
from heimdall.domain.models import Observation

from .utils import fail, ok, timeout, truncate_payload

_SOURCE = "victoriametrics"
_QUERY_PATH = "/api/v1/query"
_EMPTY_PAYLOAD = "no data"


class VictoriaMetrics:
    def __init__(self, base_url: str, http: HttpClient) -> None:
        self._base_url = base_url.rstrip("/")
        self._http = http

    async def query(self, metricsql: str) -> Observation:
        url = f"{self._base_url}{_QUERY_PATH}"
        params: dict[str, str] = {"query": metricsql}
        try:
            async with self._http.get(url, params=params, timeout=timeout()) as resp:
                text = await resp.text()
                if resp.status != 200:
                    return fail(_SOURCE, f"{resp.status} {truncate_payload(text)}")
                try:
                    parsed: object = json.loads(text)
                except json.JSONDecodeError as exc:
                    return fail(_SOURCE, str(exc))
                lines = self._flatten_vector(parsed)
                if not lines:
                    return ok(_SOURCE, _EMPTY_PAYLOAD)
                return ok(_SOURCE, truncate_payload("\n".join(lines)))
        except TimeoutError as exc:
            return fail(_SOURCE, str(exc) or "timeout")
        except HttpError as exc:
            return fail(_SOURCE, str(exc))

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
