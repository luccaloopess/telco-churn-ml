import pytest

from src import config
from src.predict import load_model, predict


def test_predict_returns_valid_probability(model, customer):
    result = predict(model, [customer])

    assert len(result) == 1
    assert 0 <= result[0]["churn_probability"] <= 1
    assert isinstance(result[0]["churn"], bool)


def test_predict_decision_follows_threshold(model, customer):
    result = predict(model, [customer], threshold=0.0)[0]

    assert result["churn"] is True  # qualquer probabilidade atinge o limiar zero


def test_predict_accepts_missing_total_charges(model, customer):
    result = predict(model, [{**customer, "TotalCharges": None}])

    assert 0 <= result[0]["churn_probability"] <= 1


def test_predict_ignores_extra_columns(model, customer):
    with_extra = predict(model, [{**customer, "customerID": "x"}])

    assert with_extra == predict(model, [customer])


def test_predict_rejects_missing_column(model, customer):
    incomplete = {k: v for k, v in customer.items() if k != "tenure"}

    with pytest.raises(ValueError, match="tenure"):
        predict(model, [incomplete])


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "inexistente.joblib")


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="modelo campeão não gerado")
def test_saved_champion_loads_and_predicts(customer):
    """O artefato versionado carrega com o código atual e prevê o cliente de exemplo."""
    result = predict(load_model(), [customer])

    assert 0 <= result[0]["churn_probability"] <= 1
