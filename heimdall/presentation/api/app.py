from fastapi import FastAPI

from .deps import FastAPIDeps
from .routes import router


def create_app(
    *,
    deps: FastAPIDeps,
) -> FastAPI:
    app = FastAPI()
    app.state.deps = deps
    app.include_router(router)
    return app
