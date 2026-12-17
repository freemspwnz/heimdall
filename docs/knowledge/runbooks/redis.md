# Redis: состояние сервиса

## Когда

Пользователь спрашивает про Redis; Celery / очередь не берёт задачи; в приложении `connection refused` / timeout к Redis; контейнер `redis` unhealthy или exited.

## Куда смотреть

1. `docker inspect redis` — Status, Health, ExitCode, Last started.
2. Loki: `{container="redis"}` за 15–30 минут (OOM, misconf, loading, rejected connections).
3. Кто клиент в inventory — обычно Heimdall Celery / сервисы на том же хосте; не путать с postgres.

## Рестарт

Рестарт `redis` запрещён. Ответ — состояние контейнера и хвост логов. Команду рестарта не писать.

```heimdall-calls
docker_inspect container=redis
loki_query container=redis since=30m
```
