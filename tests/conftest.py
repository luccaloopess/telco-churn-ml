"""Fixtures com dados sintéticos: os testes não dependem do dataset real nem do modelo salvo."""

import pandas as pd
import pytest

from src.api.schemas import EXAMPLE_CUSTOMER
from src.train import train


@pytest.fixture
def customer() -> dict:
    """Um cliente válido, no formato de entrada da API."""
    return dict(EXAMPLE_CUSTOMER)


@pytest.fixture
def raw_df(customer) -> pd.DataFrame:
    """60 clientes no formato bruto do CSV, incluindo TotalCharges em branco (cliente novo)."""
    rows = [
        {
            **customer,
            "customerID": f"id-{i}",
            "tenure": i,
            "Contract": ["Month-to-month", "One year", "Two year"][i % 3],
            "TotalCharges": " " if i == 0 else str(i * 55.5),
            "Churn": "Yes" if i % 4 == 0 else "No",  # padrão diferente do Contract: classes não separáveis
        }
        for i in range(60)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def model(raw_df):
    """Pipeline do campeão treinado nos dados sintéticos, com o mesmo código do treino real."""
    return train(raw_df)[0]
