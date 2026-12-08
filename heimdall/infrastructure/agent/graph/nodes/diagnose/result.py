from pydantic import BaseModel, Field


class DiagnoseResult(BaseModel):
    hypothesis: str = Field(description="Краткая гипотеза причины по фактам и runbook")
    confidence: float = Field(
        ge=0,
        le=1,
        description="Уверенность в гипотезе, число от 0 до 1",
    )
    unknown: str = Field(
        default="",
        description="Каких данных не хватило; пустая строка, если всё нужное есть",
    )
    report: str = Field(
        default="",
        description=(
            "Одно-три предложения по-русски: состояние сервиса или хоста "
            "по наблюдениям этого хода"
        ),
    )
