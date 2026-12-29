import os

from dotenv import load_dotenv
from taskiq import AsyncBroker, TaskiqEvents

from .broker import build_broker
from .events import worker_shutdown, worker_startup
from .tasks import ask, ingest, resume


def build_worker() -> AsyncBroker:
    load_dotenv(override=True)
    redis_url = os.environ.get("REDIS_URL", "redis://redis:6379/0")
    broker = build_broker(redis_url)

    broker.add_event_handler(TaskiqEvents.WORKER_STARTUP, worker_startup)
    broker.add_event_handler(TaskiqEvents.WORKER_SHUTDOWN, worker_shutdown)

    broker.register_task(ingest, "heimdall.ingest")
    broker.register_task(ask, "heimdall.ask")
    broker.register_task(resume, "heimdall.resume")

    return broker
