import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore as LCVectorStore
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from heimdall.application.protocols import HttpClient, Logger, VectorStore

from ...constants import RETRIEVE_FETCH_K, RETRIEVE_TOP_K
from ...settings import WorkerSettings
from ..compressors import RerankCompressor
from ..cross_encoders import build_cross_encoder
from ..llms import build_gigachat
from ..retrievers import RerankRetriever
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
from .runner import LangGraphRunner
from .state import GraphState


@asynccontextmanager
async def build_graph(
    settings: WorkerSettings,
    store: LCVectorStore,
    embeddings: Embeddings,
    semaphore: asyncio.Semaphore,
    http: HttpClient,
    unix: HttpClient,
    logger: Logger,
) -> AsyncIterator[LangGraphRunner]:

    async with AsyncExitStack() as stack:
        checkpointer = await stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(settings.checkpoint_path)
        )
        chat = build_gigachat(settings, semaphore, logger)
        docker = Docker(settings.docker_host, unix, logger)
        loki = Loki(settings.loki_url, http, logger)
        vm = VictoriaMetrics(settings.victoriametrics_url, http, logger)
        toolkit = ReadToolkit(docker, loki, vm)
        encoder = build_cross_encoder(settings, http, logger)
        compressor = RerankCompressor(
            encoder=encoder,
            logger=logger,
            top_n=RETRIEVE_FETCH_K,
        )
        retriever = RerankRetriever(
            store=store,
            compressor=compressor,
            logger=logger,
            fetch_k=RETRIEVE_FETCH_K,
            top_k=RETRIEVE_TOP_K,
        )
        # The retriever needs LC search, classify/retrieve need metadata lookup.
        if not isinstance(store, VectorStore):
            raise TypeError(
                f"{type(store).__name__} does not implement "
                "heimdall.application.protocols.VectorStore"
            )

        graph = StateGraph(GraphState)
        graph.add_node(
            "classify", await classify.create(chat, embeddings, store, logger)
        )
        graph.add_node("retrieve", retrieve(retriever, store, logger))
        graph.add_node("preflight", preflight(toolkit, logger))
        graph.add_node("investigate", investigate(chat, toolkit.get_tools(), logger))
        graph.add_node("tools", ToolNode(toolkit.get_tools()))
        graph.add_node("answer", answer(chat, logger))
        graph.add_node("diagnose", await diagnose.create(chat, embeddings, logger))
        graph.add_node("propose", await propose.create(chat, embeddings, logger))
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

        compiled = graph.compile(checkpointer)
        yield LangGraphRunner(compiled, logger)
