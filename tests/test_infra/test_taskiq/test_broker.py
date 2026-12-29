from heimdall.infrastructure.taskiq.broker import build_broker
from taskiq_redis import RedisAsyncResultBackend

REDIS_URL = "redis://127.0.0.1:6379/0"


def test_results_live_ten_minutes_and_survive_reading() -> None:
    backend = build_broker(REDIS_URL).result_backend
    assert isinstance(backend, RedisAsyncResultBackend)
    assert backend.result_ex_time == 600
    assert backend.result_px_time is None
    assert backend.keep_results is True


def test_idle_worker_waits_for_tasks_without_socket_timeout() -> None:
    broker = build_broker(REDIS_URL)
    assert broker.connection_pool.connection_kwargs["socket_timeout"] is None


def test_broker_uses_heimdall_queue() -> None:
    broker = build_broker(REDIS_URL)
    assert broker.queue_name == "heimdall_queue"
