from langchain_core.embeddings import Embeddings
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

from ..shared import _EXAMPLE_PROMPT, _ROLE
from .examples import DIAGNOSE_EXAMPLES

DIAGNOSE_SYSTEM = (
    f"""{_ROLE}
Во входных данных: вопрос, знания из runbook, наблюдения и при наличии \
заметки расследования.
Задача: сформулируй гипотезу по собранным фактам и runbook-ам.
В отчёте назови, что сейчас, и те числа или строки, без которых статус неясен.
Спокойные метрики не перечисляй.
Сырой лог цитируй, только если без этой строки статус неясен или человек попросил логи.
"""
    "Не проси человека смотреть логи, метрики или docker.\n"
    "Не пиши команду рестарта."
)


async def build_diagnose_prompt(embeddings: Embeddings) -> ChatPromptTemplate:
    selector = await SemanticSimilarityExampleSelector.afrom_examples(
        DIAGNOSE_EXAMPLES,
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
            ("system", DIAGNOSE_SYSTEM),
            few_shot,
            ("human", "{input}"),
        ]
    )
