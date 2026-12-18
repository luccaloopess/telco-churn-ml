"""Separação de features e alvo e pipeline de pré-processamento do modelo campeão.

O pré-processador reproduz exatamente as decisões da EDA (notebooks/01_eda.ipynb) e é o
mesmo avaliado nos notebooks de modelagem. Toda transformação fica dentro do pipeline,
para que treino e inferência apliquem o mesmo tratamento aos dados brutos.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def to_numeric(X: pd.DataFrame) -> pd.DataFrame:
    """Converte as colunas para número; texto inválido (ex.: espaços em TotalCharges) vira NaN."""
    return X.apply(pd.to_numeric, errors="coerce")


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa as features do alvo, convertendo Yes/No em 1/0."""
    y = df[config.TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError(f"A coluna {config.TARGET} deve conter apenas 'Yes' ou 'No'.")
    return df[config.FEATURES], y.astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Monta o pré-processador, que deve ser ajustado somente nos dados de treino."""
    numeric = Pipeline(
        [
            # feature_names_out='one-to-one' preserva os nomes das colunas para inspeção
            ("to_numeric", FunctionTransformer(to_numeric, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median")),  # TotalCharges vazio em clientes novos
            ("scale", StandardScaler()),  # média 0 e desvio-padrão 1
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),  # proteção contra campos vazios
            ("encode", OneHotEncoder(handle_unknown="ignore")),  # categoria nova vira vetor de zeros
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, config.NUMERIC_FEATURES),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ]
    )
