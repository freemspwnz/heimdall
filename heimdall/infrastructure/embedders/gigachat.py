from langchain_gigachat import GigaChatEmbeddings

from heimdall.application.exceptions import EmbeddingsUnavailable

from ..settings import Settings


class GigaChatEmbedder:
    def __init__(self, embeddings: GigaChatEmbeddings) -> None:
        self._embeddings = embeddings

    async def embed(
        self, texts: list[str], *, query: bool = False
    ) -> list[list[float]]:
        if not texts:
            return []
        try:
            if query:
                if len(texts) == 1:
                    return [await self._embeddings.aembed_query(texts[0])]
                return [await self._embeddings.aembed_query(t) for t in texts]
            return await self._embeddings.aembed_documents(texts)
        except Exception as exc:
            raise EmbeddingsUnavailable(str(exc)) from exc


def build_giga_embedder(settings: Settings) -> GigaChatEmbedder:

    embeddings = GigaChatEmbeddings(
        base_url=settings.gigachat_base_url,
        credentials=settings.gigachat_credentials,
        scope=settings.gigachat_scope,
        model=settings.gigachat_embedder_model,
        verify_ssl_certs=settings.gigachat_verify_ssl,
    )
    return GigaChatEmbedder(embeddings)
