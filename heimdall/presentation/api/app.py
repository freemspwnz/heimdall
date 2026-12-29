from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from heimdall.application.exceptions import QueueManagerUnavailable
from heimdall.application.protocols import Logger, QueueManager

from .routes import router


def create_app(
    *,
    queue_manager: QueueManager,
    logger: Logger,
) -> FastAPI:
    app = FastAPI()
    app.state.queue_manager = queue_manager
    app.state.logger = logger
    app.include_router(router)
    app.add_exception_handler(QueueManagerUnavailable, _queue_unavailable)
    return app


async def _queue_unavailable(request: Request, exc: Exception) -> JSONResponse:
    logger: Logger = request.app.state.logger
    logger.warning("queue unavailable path={}", request.url.path)
    return JSONResponse(status_code=503, content={"detail": "queue unavailable"})
