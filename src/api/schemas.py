"""Contratos de entrada e saída da API.

A entrada reproduz as 19 colunas brutas do dataset, com as mesmas categorias. Valores
fora do contrato são rejeitados com erro 422 antes de chegar ao modelo.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]

EXAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.7,
    "TotalCharges": 151.65,
}


class CustomerFeatures(BaseModel):
    """Dados de um cliente, no formato das colunas do dataset Telco Customer Churn."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_CUSTOMER]})

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(description="1 se o cliente é idoso")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, description="Meses como cliente")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, description="Valor da mensalidade")
    TotalCharges: float | None = Field(
        default=None,
        ge=0,
        description="Total já cobrado; pode faltar para clientes novos (o modelo imputa o valor)",
    )


class PredictionResponse(BaseModel):
    """Probabilidade de churn e decisão de abordagem no limiar configurado."""

    churn_probability: float = Field(ge=0, le=1, description="Probabilidade estimada de cancelamento")
    churn: bool = Field(description="True se a probabilidade atinge o limiar: cliente indicado para retenção")
    threshold: float = Field(ge=0, le=1, description="Limiar de decisão usado (config.THRESHOLD)")
