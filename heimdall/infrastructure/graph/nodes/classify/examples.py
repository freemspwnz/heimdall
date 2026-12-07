CLASSIFY_EXAMPLES = [
    {
        "input": "что ты умеешь?",
        "output": '{"question_kind":"meta","runbooks":[]}',
    },
    {
        "input": "что с бд?",
        "output": '{"question_kind":"status","runbooks":["postgres.md"]}',
    },
    {
        "input": "postgres не отвечает",
        "output": '{"question_kind":"diagnose","runbooks":["postgres.md"]}',
    },
    {
        "input": "какие ошибки есть в логах туннеля?",
        "output": '{"question_kind":"diagnose","runbooks":["tunnel.md"]}',
    },
    {
        "input": "почему отвалился vpn?",
        "output": '{"question_kind":"diagnose","runbooks":["tunnel.md"]}',
    },
    {
        "input": "какие метрики ты видишь в victoriametrics?",
        "output": '{"question_kind":"status","runbooks":["observability.md"]}',
    },
    {
        "input": "логи каких контейнеров ты видишь в loki?",
        "output": '{"question_kind":"status","runbooks":["observability.md"]}',
    },
    {
        "input": "напиши все контейнеры которые ты видишь на хосте",
        "output": '{"question_kind":"status","runbooks":["host.md"]}',
    },
    {
        "input": "как дела с gitea?",
        "output": '{"question_kind":"status","runbooks":["gitea.md"]}',
    },
    {
        "input": "почему 502 на сайте?",
        "output": '{"question_kind":"diagnose","runbooks":["traefik.md"]}',
    },
    {
        "input": "jellyfin не играет",
        "output": '{"question_kind":"diagnose","runbooks":["media.md"]}',
    },
    {
        "input": "перезапусти jellyfin",
        "output": '{"question_kind":"action","runbooks":["media.md"]}',
    },
    {
        "input": "как дела с redis?",
        "output": '{"question_kind":"status","runbooks":["redis.md"]}',
    },
    {
        "input": "не открывается nextcloud",
        "output": '{"question_kind":"diagnose","runbooks":["nextcloud.md"]}',
    },
]
