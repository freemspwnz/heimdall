from typing import Literal

from pydantic import BaseModel, Field


class ActionOut(BaseModel):
    tool: Literal["restart"] = Field(description="Единственное действие: restart")
    target: str = Field(description="Имя контейнера для рестарта")
    reason: str = Field(description="Почему нужен рестарт")
    risk: str = Field(description="Основной риск рестарта")


class ProposeResult(BaseModel):
    action: ActionOut | None = Field(
        description=(
            "Предлагаемое действие или null, если рестарт не нужен или небезопасно"
        )
    )
    report: str = Field(
        default="",
        description=(
            "Одно-три предложения по-русски: состояние сервиса или хоста "
            "по наблюдениям этого хода"
        ),
    )
