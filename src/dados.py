"""Leitura do CSV e divisão desenvolvimento/teste."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ATRIBUTOS, CAMINHO_DADOS, SEED, TARGET, TEST_SIZE


def carregar_dados(caminho=CAMINHO_DADOS):
    """Lê o CSV e verifica se todas as colunas esperadas existem."""
    df = pd.read_csv(caminho)

    faltando = set(ATRIBUTOS + [TARGET]) - set(df.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes no CSV: {sorted(faltando)}")

    return df


def separar_desenvolvimento_teste(df):
    """Divide os dados em desenvolvimento (80%) e teste (20%) de forma estratificada."""
    X = df[ATRIBUTOS]
    y = df[TARGET]

    X_dev, X_teste, y_dev, y_teste = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    return X_dev, X_teste, y_dev, y_teste
