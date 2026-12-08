DIAGNOSE_EXAMPLES = [
    {
        "input": (
            "Вопрос: postgres не отвечает\n"
            "Наблюдения: docker_inspect postgres — Status=running, Health=unhealthy; "
            'loki {container="postgres"} — FATAL: could not write to log file '
            "No space left on device\n"
            "Заметки: диск на хосте забит"
        ),
        "output": (
            '{"hypothesis":"Postgres unhealthy из-за нехватки места на диске хоста: '
            'не может писать лог",'
            '"confidence":0.9,'
            '"unknown":"",'
            '"report":"Postgres running, но unhealthy: в логе FATAL "'
            '"No space left on device."}'
        ),
    },
    {
        "input": (
            "Вопрос: что с gitea?\n"
            "Наблюдения: docker_inspect gitea — Status=exited; "
            'loki {container="gitea"} — no streams; vm gitea_up — no data\n'
            "Заметки: контейнер не запущен"
        ),
        "output": (
            '{"hypothesis":"Gitea остановлен (exited); '
            '"причина остановки по логам и метрикам не видна",'
            '"confidence":0.55,'
            '"unknown":"логи gitea до остановки и событие stop/oom",'
            '"report":"Gitea в статусе exited; свежих логов и метрик нет."}'
        ),
    },
    {
        "input": (
            "Вопрос: почему туннель отвалился?\n"
            "Наблюдения: docker_inspect 3x-ui — Status=running, Health=healthy; "
            'loki {container_name="3x-ui"} — connection reset by peer к upstream; '
            'vm container_last_seen{container_name="3x-ui"} свежий\n'
            "Заметки: контейнер жив, рвётся сессия; удалённый VPN-хост не проверяли"
        ),
        "output": (
            '{"hypothesis":"Контейнер 3x-ui жив, обрыв на сетевом пути/upstream, "'
            '"а не падение процесса",'
            '"confidence":0.7,'
            '"unknown":"состояние peer/upstream с другой стороны",'
            '"report":"3x-ui running/healthy, в логе connection reset by peer; "'
            '"удалённый VPN-хост не проверяли."}'
        ),
    },
    {
        "input": (
            "Вопрос: всё ли с whoami?\n"
            "Наблюдения: docker_inspect whoami — Status=running, Health=healthy; "
            "vm up=1; loki — без ошибок за 15m"
        ),
        "output": (
            '{"hypothesis":"Whoami в норме: контейнер healthy, метрика up=1, "'
            '"ошибок в логах нет",'
            '"confidence":0.85,'
            '"unknown":"",'
            '"report":"whoami running/healthy, up=1, ошибок в логах за 15m нет."}'
        ),
    },
    {
        "input": (
            "Вопрос: почему 502 на сервисе?\n"
            "Наблюдения: docker_inspect app — Status=running; "
            "loki traefik — 502 bad gateway upstream timed out; "
            "vm app_up=1, latency p99 высокий\n"
            "Заметки: снаружи 502, процесс жив"
        ),
        "output": (
            '{"hypothesis":"502 из-за таймаута upstream: "'
            '"приложение отвечает слишком медленно, не down",'
            '"confidence":0.75,'
            '"unknown":"профиль нагрузки и медленные запросы внутри app",'
            '"report":"app running, up=1; "'
            '"traefik пишет upstream timed out при высоком p99."}'
        ),
    },
]
