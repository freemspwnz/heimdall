from typing import Annotated, cast

from fastapi import Depends, Request

from heimdall.application.protocols import Logger, QueueManager


def get_queue_manager(request: Request) -> QueueManager:
    return cast(QueueManager, request.app.state.queue_manager)


def get_logger(request: Request) -> Logger:
    return cast(Logger, request.app.state.logger)


QueueManagerDep = Annotated[QueueManager, Depends(get_queue_manager)]
LoggerDep = Annotated[Logger, Depends(get_logger)]
