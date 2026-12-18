"""Inferência com o modelo salvo.

O pipeline salvo contém o pré-processamento, então recebe os dados brutos do cliente,
no mesmo formato das colunas do dataset original.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config


def load_model(path: Path = config.MODEL_PATH) -> Pipeline:
    """Carrega o pipeline treinado. Use apenas arquivos de origem confiável."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {path}. Execute: python -m src.train"
        )
    return joblib.load(path)


def predict(
    model: Pipeline,
    records: list[dict],
    threshold: float = config.THRESHOLD,
) -> list[dict]:
    """Retorna a probabilidade de churn de cada registro e a decisão no limiar."""
    df = pd.DataFrame(records)
    missing = set(config.FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes nos registros: {sorted(missing)}")
    X = df[config.FEATURES]  # ordem do treino; colunas extras (ex.: customerID) são ignoradas
    probabilities = model.predict_proba(X)[:, 1]
    return [
        {"churn_probability": float(p), "churn": bool(p >= threshold)}
        for p in probabilities
    ]
