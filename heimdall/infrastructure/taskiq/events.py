from taskiq import TaskiqState

from ..container import Container
from ..loguru import get_logger
from ..settings import Settings


async def worker_startup(state: TaskiqState) -> None:
    settings = Settings()
    logger = get_logger(settings)
    cm = Container.open(settings, logger)
    container = await cm.__aenter__()
    state.cm = cm
    state.ingest = container.ingest_uc
    state.investigate = container.investigate_uc
    state.resume = container.resume_uc
    state.logger = container.logger
    logger.debug("worker started")


async def worker_shutdown(state: TaskiqState) -> None:
    cm = getattr(state, "cm", None)
    if cm is not None:
        await cm.__aexit__(None, None, None)
    logger = getattr(state, "logger", None)
    if logger is not None:
        logger.debug("worker stopped")
