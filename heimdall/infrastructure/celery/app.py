from celery import Celery

from ..settings import Settings
from . import signals, tasks  # noqa: F401

settings = Settings()

app = Celery("heimdall", broker=settings.redis_url, backend=settings.redis_url)
app.conf.task_track_started = True
app.autodiscover_tasks(["heimdall.infrastructure.celery"])
