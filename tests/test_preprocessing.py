import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocessing import build_preprocessor, split_features_target, to_numeric


def test_to_numeric_converts_blank_to_nan():
    converted = to_numeric(pd.DataFrame({"TotalCharges": ["10.5", " ", "20"]}))

    assert converted["TotalCharges"].isna().sum() == 1
    assert converted["TotalCharges"].iloc[0] == 10.5


def test_split_features_target(raw_df):
    X, y = split_features_target(raw_df)

    assert list(X.columns) == config.FEATURES  # sem customerID e sem o alvo
    assert set(y) == {0, 1}


def test_split_features_target_rejects_invalid_target(raw_df):
    with pytest.raises(ValueError):
        split_features_target(raw_df.assign(Churn="Talvez"))


def test_preprocessor_output_has_no_missing_values(raw_df):
    X, _ = split_features_target(raw_df)  # TotalCharges ainda como texto, com um valor em branco
    transformed = build_preprocessor().fit_transform(X)

    assert isinstance(transformed, np.ndarray)  # saída densa (não esparsa): o modelo recebe um array comum
    assert transformed.shape[0] == len(raw_df)
    assert not np.isnan(transformed).any()


def test_preprocessor_ignores_unknown_category(raw_df):
    X, _ = split_features_target(raw_df)
    preprocessor = build_preprocessor().fit(X)
    unseen = X.head(1).assign(PaymentMethod="Pix")  # categoria que não existe no treino

    assert preprocessor.transform(unseen).shape[1] == preprocessor.transform(X.head(1)).shape[1]
