import pytest
from fastapi.testclient import TestClient

from src import config
from src.api import main
from src.api.main import app, get_model


@pytest.fixture
def client(model):
    app.dependency_overrides[get_model] = lambda: model  # usa o modelo sintético, não o arquivo salvo
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client, customer):
    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["churn"], bool)
    assert body["threshold"] == config.THRESHOLD


def test_predict_accepts_missing_total_charges(client, customer):
    customer.pop("TotalCharges")

    assert client.post("/predict", json=customer).status_code == 200


@pytest.mark.parametrize(
    "change",
    [
        {"tenure": -1},  # valor fora da faixa
        {"PaymentMethod": "Pix"},  # categoria fora do contrato
        {"customerID": "x"},  # campo não previsto
    ],
)
def test_predict_rejects_invalid_input(client, customer, change):
    assert client.post("/predict", json={**customer, **change}).status_code == 422


def test_predict_rejects_missing_field(client, customer):
    customer.pop("Contract")

    assert client.post("/predict", json=customer).status_code == 422


def test_predict_returns_503_without_model(customer, monkeypatch):
    def missing_model():
        raise FileNotFoundError

    main._cached_model.cache_clear()
    monkeypatch.setattr(main, "load_model", missing_model)
    try:
        response = TestClient(app).post("/predict", json=customer)
    finally:
        main._cached_model.cache_clear()  # não deixa o erro em cache para outros testes

    assert response.status_code == 503
