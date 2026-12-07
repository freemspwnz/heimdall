CLASSIFY_EXAMPLES = [
    {
        "input": "что ты умеешь?",
        "output": '{"question_kind":"meta","runbooks":[]}',
    },
    {
        "input": "postgres не отвечает",
        "output": '{"question_kind":"diagnose","runbooks":["postgres.md"]}',
    },
    {
        "input": "что с бд?",
        "output": '{"question_kind":"status","runbooks":["postgres.md"]}',
    },
    {
        "input": "перезапусти nginx",
        "output": '{"question_kind":"action","runbooks":["nginx.md"]}',
    },
]
