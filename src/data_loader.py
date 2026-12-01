"""Leitura e validação dos dados brutos."""

from pathlib import Path

import pandas as pd

from src import config


def load_raw_data(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Carrega o CSV bruto e valida se as colunas esperadas existem."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em {path}. Veja a seção 'Dados' do README."
        )
    df = pd.read_csv(path)
    missing = set(config.FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no dataset: {sorted(missing)}")
    return df
