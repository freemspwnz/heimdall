import asyncio
import json

from langchain_core.cross_encoders import BaseCrossEncoder

from heimdall.application.exceptions import CrossEncoderUnavailable, HttpError
from heimdall.application.protocols import HttpClient, Logger

from ...aiohttp import build_timeout


class LlamaCppCrossEncoder(BaseCrossEncoder):
    _RERANK_TIMEOUT_SECONDS = 30.0

    def __init__(
        self, base_url: str, model: str, http: HttpClient, logger: Logger
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._loop = asyncio.get_running_loop()
        self._http = http
        self._logger = logger.bind(module=self.__class__.__name__)

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        if not text_pairs:
            return []
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            raise RuntimeError("cross encoder must not be called from the same loop")
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._ascore(text_pairs), self._loop
            )
            return future.result()
        except HttpError as exc:
            raise CrossEncoderUnavailable(str(exc)) from exc

    async def _ascore(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        self._logger.debug("score pairs={}", len(text_pairs))
        scores = [0.0] * len(text_pairs)
        groups: dict[str, list[int]] = {}
        for index, (query, _) in enumerate(text_pairs):
            groups.setdefault(query, []).append(index)
        for query, indexes in groups.items():
            documents = [text_pairs[index][1] for index in indexes]
            group_scores = await self._rerank(query, documents)
            for index, score in zip(indexes, group_scores, strict=True):
                scores[index] = score
        return scores

    async def _rerank(self, query: str, documents: list[str]) -> list[float]:
        url = f"{self._base_url}/v1/rerank"
        async with self._http.post(
            url,
            json={
                "model": self._model,
                "query": query,
                "documents": documents,
            },
            timeout=build_timeout(total=self._RERANK_TIMEOUT_SECONDS),
        ) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise HttpError(f"POST {url} failed: {resp.status} {text}")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HttpError(f"POST {url} returned invalid json") from exc
        return self._scores_in_input_order(payload, len(documents))

    @staticmethod
    def _scores_in_input_order(payload: object, size: int) -> list[float]:
        if not isinstance(payload, dict):
            raise HttpError("rerank response is not an object")
        results = payload.get("results")
        if not isinstance(results, list) or len(results) != size:
            raise HttpError("rerank response has unexpected results")
        scores = [0.0] * size
        seen: set[int] = set()
        for item in results:
            if not isinstance(item, dict):
                raise HttpError("rerank result is not an object")
            index = item.get("index")
            score = item.get("relevance_score")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= size
                or index in seen
            ):
                raise HttpError("rerank result has invalid index")
            if not isinstance(score, int | float) or isinstance(score, bool):
                raise HttpError("rerank result has invalid score")
            seen.add(index)
            scores[index] = float(score)
        return scores
