# Redis: состояние сервиса

## Когда

Пользователь спрашивает про Redis; Taskiq / очередь не берёт задачи; `serve` отвечает `queue unavailable` или `проверьте heimdall-worker`; в приложении `connection refused` / timeout к Redis; контейнер `redis` unhealthy или exited.

## Куда смотреть

1. `docker inspect redis` — Status, Health, ExitCode, Last started.
2. Loki: `{container="redis"}` за 15–30 минут (OOM, misconf, loading, rejected connections).
3. Кто клиент в inventory — обычно Heimdall `serve` и `heimdall-worker` / сервисы на том же хосте; не путать с postgres.

## Рестарт

Рестарт `redis` запрещён. Ответ — состояние контейнера и хвост логов. Команду рестарта не писать.

## Checks

docker_inspect container=redis
loki_query container=redis since=30m
