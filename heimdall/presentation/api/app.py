from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from heimdall.application.exceptions import SchedulerUnavailable
from heimdall.application.protocols import Logger, Scheduler

from .routes import router


def create_app(
    *,
    scheduler: Scheduler,
    logger: Logger,
) -> FastAPI:
    app = FastAPI()
    app.state.scheduler = scheduler
    app.state.logger = logger
    app.include_router(router)
    app.add_exception_handler(SchedulerUnavailable, _queue_unavailable)
    return app


async def _queue_unavailable(request: Request, exc: Exception) -> JSONResponse:
    logger: Logger = request.app.state.logger
    logger.warning("queue unavailable path={}", request.url.path)
    return JSONResponse(status_code=503, content={"detail": "queue unavailable"})
