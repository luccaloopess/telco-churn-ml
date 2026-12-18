"""Treino do modelo campeão. Uso: python -m src.train

Reproduz o campeão escolhido em notebooks/03_model_comparison.ipynb: mesma divisão
treino/teste, mesmo pré-processamento e mesma configuração da regressão logística.
"""

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.data_loader import load_raw_data
from src.evaluate import evaluate_model
from src.preprocessing import build_preprocessor, split_features_target


def build_model() -> Pipeline:
    """Campeão: pré-processador + regressão logística, na configuração avaliada nos notebooks."""
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
        ]
    )


def train(df: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Treina o campeão no conjunto de treino e devolve as métricas no conjunto de teste."""
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    model = build_model().fit(X_train, y_train)
    return model, evaluate_model(model, X_test, y_test)


def main() -> None:
    model, metrics = train(load_raw_data())
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    print(f"Métricas no teste (limiar {config.THRESHOLD}):")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Modelo salvo em {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
