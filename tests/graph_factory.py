"""Сборка графа для тестов/evals без прод-DI и без правок runtime builder."""

from typing import Any

from heimdall.application.protocols import Logger, VectorStore
from heimdall.infrastructure.agent.graph.edges import (
    after_confirm,
    after_diagnose,
    after_investigate,
    after_preflight,
    after_propose,
)
from heimdall.infrastructure.agent.graph.nodes import (
    answer,
    classify,
    confirm,
    diagnose,
    execute,
    investigate,
    preflight,
    propose,
    retrieve,
    verify,
)
from heimdall.infrastructure.agent.graph.state import GraphState
from heimdall.infrastructure.agent.tools import ReadToolkit
from heimdall.infrastructure.constants import RETRIEVE_TOP_K
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore as LCVectorStore
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode


async def build_test_graph(
    *,
    store: LCVectorStore,
    embedder: Embeddings,
    chat: BaseChatModel,
    docker: Any,
    loki: Any,
    vm: Any,
    logger: Logger,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[GraphState, Any, GraphState, GraphState]:
    toolkit = ReadToolkit(docker, loki, vm)  # type: ignore[arg-type]
    tools = toolkit.get_tools()

    retriever = store.as_retriever(search_kwargs={"k": RETRIEVE_TOP_K})
    if not isinstance(store, VectorStore):
        raise TypeError(
            f"{type(store).__name__} does not implement "
            "heimdall.application.protocols.VectorStore"
        )

    graph = StateGraph(GraphState)
    graph.add_node("classify", await classify.create(chat, embedder, store, logger))
    graph.add_node("retrieve", retrieve(retriever, store, logger))
    graph.add_node("preflight", preflight(toolkit, logger))
    graph.add_node("investigate", investigate(chat, tools, logger))
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("answer", answer(chat, logger))
    graph.add_node("diagnose", await diagnose.create(chat, embedder, logger))
    graph.add_node("propose", await propose.create(chat, embedder, logger))
    graph.add_node("confirm", confirm(logger))
    graph.add_node("execute", execute(docker, logger))
    graph.add_node("verify", verify(chat, docker, logger))

    graph.add_edge(START, "classify")
    graph.add_edge("classify", "retrieve")
    graph.add_edge("retrieve", "preflight")
    graph.add_edge("tools", "investigate")
    graph.add_edge("answer", END)

    graph.add_conditional_edges(
        "preflight",
        after_preflight,
        {"tools": "tools", "investigate": "investigate"},
    )
    graph.add_conditional_edges(
        "investigate",
        after_investigate,
        {"tools": "tools", "answer": "answer", "diagnose": "diagnose"},
    )
    graph.add_conditional_edges(
        "diagnose",
        after_diagnose,
        {"investigate": "investigate", "propose": "propose"},
    )
    graph.add_conditional_edges(
        "propose",
        after_propose,
        {"confirm": "confirm", "end": END},
    )
    graph.add_conditional_edges(
        "confirm",
        after_confirm,
        {"execute": "execute", "end": END},
    )
    graph.add_edge("execute", "verify")
    graph.add_edge("verify", END)

    return graph.compile(checkpointer or MemorySaver())
