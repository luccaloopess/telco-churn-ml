"""API de predição de churn. Uso: uvicorn src.api.main:app --reload"""

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from sklearn.pipeline import Pipeline

from src import config
from src.api.schemas import CustomerFeatures, PredictionResponse
from src.predict import load_model, predict

app = FastAPI(
    title="Telco Churn API",
    version="1.0.0",
    description=(
        "Estima a probabilidade de cancelamento de um cliente de telecomunicações e indica "
        f"se ele deve ser abordado pela equipe de retenção (limiar de decisão {config.THRESHOLD})."
    ),
)


@lru_cache
def _cached_model() -> Pipeline:
    """Carrega o modelo uma única vez e reaproveita nas requisições seguintes."""
    return load_model()


def get_model() -> Pipeline:
    """Dependência do endpoint /predict: devolve o modelo ou responde 503 se ele não existir."""
    try:
        return _cached_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail="Modelo indisponível.") from error


@app.get("/health")
def health() -> dict[str, str]:
    """Verifica se a API está no ar."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(
    customer: CustomerFeatures,
    model: Pipeline = Depends(get_model),
) -> dict:
    """Recebe os dados de um cliente e retorna a propensão de churn."""
    result = predict(model, [customer.model_dump()])[0]
    return {**result, "threshold": config.THRESHOLD}
