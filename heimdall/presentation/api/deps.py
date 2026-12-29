from typing import Annotated, cast

from fastapi import Depends, Request

from heimdall.application.protocols import Logger, Scheduler


def get_scheduler(request: Request) -> Scheduler:
    return cast(Scheduler, request.app.state.scheduler)


def get_logger(request: Request) -> Logger:
    return cast(Logger, request.app.state.logger)


SchedulerDep = Annotated[Scheduler, Depends(get_scheduler)]
LoggerDep = Annotated[Logger, Depends(get_logger)]
