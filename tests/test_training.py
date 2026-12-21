import pytest

from src import config
from src.data_loader import load_raw_data
from src.evaluate import evaluate_model
from src.train import train

EXPECTED_METRICS = {"roc_auc", "pr_auc", "precision", "recall", "f1"}


def test_load_raw_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "inexistente.csv")


def test_load_raw_data_missing_column(tmp_path, raw_df):
    path = tmp_path / "sem_tenure.csv"
    raw_df.drop(columns="tenure").to_csv(path, index=False)

    with pytest.raises(ValueError, match="tenure"):
        load_raw_data(path)


def test_load_raw_data_reads_valid_file(tmp_path, raw_df):
    path = tmp_path / "valido.csv"
    raw_df.to_csv(path, index=False)

    assert len(load_raw_data(path)) == len(raw_df)


def test_train_returns_fitted_pipeline_and_metrics(raw_df):
    model, metrics = train(raw_df)

    assert list(model.named_steps) == ["prep", "model"]  # mesma estrutura do campeão salvo
    assert set(metrics) == EXPECTED_METRICS


def test_evaluate_model_metrics_in_valid_range(model, raw_df):
    X, y = raw_df[config.FEATURES], (raw_df[config.TARGET] == "Yes").astype(int)
    metrics = evaluate_model(model, X, y)

    assert set(metrics) == EXPECTED_METRICS
    assert all(0 <= value <= 1 for value in metrics.values())


def test_evaluate_model_uses_given_threshold(model, raw_df):
    X, y = raw_df[config.FEATURES], (raw_df[config.TARGET] == "Yes").astype(int)

    assert evaluate_model(model, X, y, threshold=0.0)["recall"] == 1.0  # limiar zero aborda todos
