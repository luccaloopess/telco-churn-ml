"""Configurações centrais do projeto."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_PATH = ROOT_DIR / "models" / "champion.joblib"

RANDOM_STATE = 42  # seed fixa: reprodutibilidade (split, CV e modelos)
TEST_SIZE = 0.2  # 20% para teste final; o restante alimenta a validação cruzada
# Limiar de decisão: menor custo na validação cruzada supondo falso negativo = 5 × falso positivo
# (notebooks/03_model_comparison.ipynb, seção 4.5). Rever quando os custos reais forem conhecidos.
THRESHOLD = 0.16

ID_COLUMN = "customerID"
TARGET = "Churn"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
