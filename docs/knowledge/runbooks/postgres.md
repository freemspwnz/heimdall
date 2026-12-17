# Postgres: unhealthy / нет логов exporter

## Когда

Контейнер `postgres` unhealthy или restarting; в Loki нет логов `postgres-exporter`; метрика `pg_up` отсутствует или равна 0; пользователь спрашивает «что с базой?» / «база не принимает соединения».

## Куда смотреть

1. `docker inspect postgres` — статус, healthcheck, exit code, последний restart.
2. Loki: `{container="postgres"}` за последние 15–30 минут (FATAL, panic, too many clients, disk).
3. VictoriaMetrics: `pg_up` (postgres-exporter) — нет серии → exporter мёртв или не скрейпится.
4. `docker inspect` / логи `postgres-exporter`.

## Рестарт

Рестарт `postgres` запрещён. Ответ — состояние: inspect, ошибки в логах, `pg_up`. Команду рестарта не писать.

```heimdall-calls
docker_inspect container=postgres
loki_query container=postgres since=30m
vm_query query=pg_up
docker_inspect container=postgres-exporter
```
