from pathlib import Path

from langchain_core.embeddings import Embeddings

from heimdall.domain.chunker import chunk_markdown
from heimdall.domain.models import Chunk

from ..exceptions import KnowledgeUnavailable
from ..protocols import VectorStore


class Ingest:
    _INVENTORY = "inventory.md"
    _RUNBOOKS_GLOB = "*.md"

    def __init__(
        self, knowledge_dir: Path, store: VectorStore, embedder: Embeddings
    ) -> None:
        self._knowledge_dir = knowledge_dir
        self._store = store
        self._embedder = embedder

    async def __call__(self) -> int:
        chunks = self._load_chunks()
        await self._store.upsert(chunks, self._embedder)
        return len(chunks)

    def _load_chunks(self) -> list[Chunk]:
        if not self._knowledge_dir.is_dir():
            raise KnowledgeUnavailable(
                f"knowledge directory not found: {self._knowledge_dir}"
            )
        chunks: list[Chunk] = []
        inventory = self._knowledge_dir / self._INVENTORY
        if inventory.is_file():
            chunks.extend(self._chunks_from(inventory))
        runbooks_dir = self._knowledge_dir / "runbooks"
        if runbooks_dir.is_dir():
            for path in sorted(runbooks_dir.glob(self._RUNBOOKS_GLOB)):
                chunks.extend(self._chunks_from(path))
        if not chunks:
            raise KnowledgeUnavailable(
                f"knowledge directory is empty: {self._knowledge_dir}"
            )
        return chunks

    def _chunks_from(self, path: Path) -> list[Chunk]:
        source = path.relative_to(self._knowledge_dir).as_posix()
        return chunk_markdown(path.read_text(encoding="utf-8"), source)
