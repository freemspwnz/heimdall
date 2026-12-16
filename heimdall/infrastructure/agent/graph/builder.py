from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from heimdall.application.protocols import Logger

from ...constants import RETRIEVE_TOP_K
from ..tools import Docker, Loki, ReadToolkit, VictoriaMetrics
from .edges import (
    after_confirm,
    after_diagnose,
    after_investigate,
    after_preflight,
    after_propose,
)
from .nodes import (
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
from .state import GraphState


@dataclass(frozen=True)
class GraphDeps:
    store: VectorStore
    embedder: Embeddings
    chat: BaseChatModel
    docker: Docker
    loki: Loki
    vm: VictoriaMetrics
    logger: Logger


def build_graph(
    *,
    deps: GraphDeps,
    checkpointer: BaseCheckpointSaver[Any],
) -> CompiledStateGraph[GraphState, Any, GraphState, GraphState]:
    toolkit = ReadToolkit(deps.docker, deps.loki, deps.vm)

    graph: StateGraph[GraphState, Any, GraphState, GraphState] = StateGraph(GraphState)

    graph.add_node("classify", classify(deps.chat, deps.embedder, deps.logger))
    graph.add_node(
        "retrieve",
        retrieve(
            deps.store.as_retriever(search_kwargs={"k": RETRIEVE_TOP_K}),
            deps.logger,
        ),
    )
    graph.add_node("preflight", preflight(toolkit, deps.logger))
    graph.add_node(
        "investigate", investigate(deps.chat, toolkit.get_tools(), deps.logger)
    )
    graph.add_node("tools", ToolNode(toolkit.get_tools()))
    graph.add_node("answer", answer(deps.chat, deps.logger))
    graph.add_node("diagnose", diagnose(deps.chat, deps.embedder, deps.logger))
    graph.add_node("propose", propose(deps.chat, deps.embedder, deps.logger))
    graph.add_node("confirm", confirm(deps.logger))
    graph.add_node("execute", execute(deps.docker, deps.logger))
    graph.add_node("verify", verify(deps.chat, deps.docker, deps.logger))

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

    return graph.compile(checkpointer=checkpointer)
