from pathlib import Path
from typing import Annotated, cast

from fastapi import Depends, Request
from langchain_core.embeddings import Embeddings

from heimdall.application.protocols import Graph, VectorStore


def get_graph(request: Request) -> Graph:
    return cast(Graph, request.app.state.graph)


GraphDep = Annotated[Graph, Depends(get_graph)]


def get_store(request: Request) -> VectorStore:
    return cast(VectorStore, request.app.state.store)


StoreDep = Annotated[VectorStore, Depends(get_store)]


def get_embedder(request: Request) -> Embeddings:
    return cast(Embeddings, request.app.state.embedder)


EmbedderDep = Annotated[Embeddings, Depends(get_embedder)]


def get_knowledge_dir(request: Request) -> Path:
    return cast(Path, request.app.state.knowledge_dir)


KnowledgeDirDep = Annotated[Path, Depends(get_knowledge_dir)]
