from langchain_core.embeddings import Embeddings
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

from .....constants import NEVER_RESTART
from ..shared import _EXAMPLE_PROMPT, _ROLE
from .examples import PROPOSE_EXAMPLES

_FORBIDDEN = ", ".join(sorted(NEVER_RESTART))

PROPOSE_SYSTEM = (
    f"""{_ROLE}
Во входных данных: вопрос, знания из runbook, наблюдения, гипотеза \
и при наличии предыдущий отчёт и заметки.
Задача: реши, есть ли безопасное действие, которое стоит предложить человеку.
Единственное разрешённое действие - рестарт контейнера.
Рестарт допустим для любого контейнера, кроме: {_FORBIDDEN}.
В отчёте назови, что сейчас, и те числа или строки, без которых статус неясен.
Спокойные метрики не перечисляй.
Сырой лог цитируй, только если без этой строки статус неясен """
    "или человек попросил логи или метрики.\n"
    "Команду рестарта пиши только внутри action.\n"
    "Если действие не нужно или небезопасно, поставь action в null.\n"
    "В report при action null нет совета, что человеку сделать самому."
)


async def build_propose_prompt(embeddings: Embeddings) -> ChatPromptTemplate:
    selector = await SemanticSimilarityExampleSelector.afrom_examples(
        PROPOSE_EXAMPLES,
        embeddings,
        InMemoryVectorStore,
        k=3,
        input_keys=["input"],
    )
    few_shot = FewShotChatMessagePromptTemplate(
        example_selector=selector,
        example_prompt=_EXAMPLE_PROMPT,
    )
    return ChatPromptTemplate.from_messages(
        [
            ("system", PROPOSE_SYSTEM),
            few_shot,
            ("human", "{input}"),
        ]
    )
