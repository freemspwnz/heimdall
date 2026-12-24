import asyncio
import json
from collections.abc import Coroutine

from langchain_core.embeddings import Embeddings

from heimdall.application.exceptions import EmbeddingsUnavailable, HttpError
from heimdall.application.protocols import HttpClient, Logger

from ...aiohttp import build_timeout
from .prefixes import _apply_prefix


class LlamaCppEmbeddings(Embeddings):
    _EMBED_TIMEOUT_SECONDS = 60.0

    def __init__(
        self,
        base_url: str,
        model: str,
        query_prefix: str,
        passage_prefix: str,
        http: HttpClient,
        logger: Logger,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._loop = asyncio.get_running_loop()
        self._http = http
        self._logger = logger.bind(module=self.__class__.__name__)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._run(self.aembed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._run(self.aembed_query(text))

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._logger.debug("embed documents count={}", len(texts))
        try:
            return await self._embed(_apply_prefix(texts, self._passage_prefix))
        except HttpError as exc:
            raise EmbeddingsUnavailable(str(exc)) from exc

    async def aembed_query(self, text: str) -> list[float]:
        self._logger.debug("embed query count=1")
        try:
            vectors = await self._embed(_apply_prefix([text], self._query_prefix))
        except HttpError as exc:
            raise EmbeddingsUnavailable(str(exc)) from exc
        return vectors[0]

    def _run[T](self, coro: Coroutine[object, object, T]) -> T:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            coro.close()
            raise RuntimeError("embeddings must not be called from the same loop")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        url = f"{self._base_url}/v1/embeddings"
        try:
            async with self._http.post(
                url,
                json={"model": self._model, "input": texts},
                timeout=build_timeout(total=self._EMBED_TIMEOUT_SECONDS),
            ) as resp:
                text = await resp.text()
                if resp.status != 200:
                    raise HttpError(f"POST {url} failed: {resp.status} {text}")
        except TimeoutError as exc:
            raise HttpError(
                f"POST {url} timed out after {self._EMBED_TIMEOUT_SECONDS:.0f}s"
            ) from exc
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HttpError(f"POST {url} returned invalid json") from exc
        return self._vectors_in_input_order(payload, len(texts))

    @staticmethod
    def _vectors_in_input_order(payload: object, size: int) -> list[list[float]]:
        if not isinstance(payload, dict):
            raise HttpError("embeddings response is not an object")
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != size:
            raise HttpError("embeddings response has unexpected data")
        vectors: list[list[float] | None] = [None] * size
        seen: set[int] = set()
        for item in data:
            if not isinstance(item, dict):
                raise HttpError("embeddings result is not an object")
            index = item.get("index")
            embedding = item.get("embedding")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= size
                or index in seen
            ):
                raise HttpError("embeddings result has invalid index")
            if not isinstance(embedding, list):
                raise HttpError("embeddings result has invalid embedding")
            values: list[float] = []
            for value in embedding:
                if not isinstance(value, int | float) or isinstance(value, bool):
                    raise HttpError("embeddings result has invalid embedding")
                values.append(float(value))
            seen.add(index)
            vectors[index] = values
        ordered: list[list[float]] = []
        for vector in vectors:
            if vector is None:
                raise HttpError("embeddings response has unexpected data")
            ordered.append(vector)
        return ordered
