# Gitea: недоступен / unhealthy

## Когда

Пользователь спрашивает про Gitea, git push/pull не идут, UI не открывается, контейнер `gitea` unhealthy или exited.

## Куда смотреть

1. `docker inspect gitea` — статус, health, exit code.
2. Loki: логи `gitea` за последние 15–30 минут.
3. При ошибках базы — ранбук postgres; `postgres` не рестартить.

## Рестарт

Рестарт `gitea` разрешён, только если контейнер не running, unhealthy или exited — после подтверждения `y` / `yes`. Живой healthy gitea не рестартить.

```heimdall-calls
docker_inspect container=gitea
loki_query container=gitea since=30m
```
