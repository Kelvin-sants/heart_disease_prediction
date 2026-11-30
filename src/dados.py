"""Carregamento dos dados e divisão desenvolvimento/teste.

A divisão existe só nesta função. Todos os notebooks a chamam, então é
impossível que dois experimentos usem conjuntos de teste diferentes.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ATRIBUTOS, CAMINHO_DADOS, SEED, TARGET, TEST_SIZE


def carregar_dados(caminho=CAMINHO_DADOS):
    """Lê o CSV e confere se as colunas esperadas estão presentes.

    Parâmetros
    ----------
    caminho : str ou Path
        Caminho do CSV. Por padrão, notebooks/database/heart.csv.

    Retorna
    -------
    pandas.DataFrame com os 11 atributos e o alvo, sem nenhuma alteração.
    """
    df = pd.read_csv(caminho)

    faltando = set(ATRIBUTOS + [TARGET]) - set(df.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes no CSV: {sorted(faltando)}")

    return df


def separar_desenvolvimento_teste(df):
    """Separa o conjunto de desenvolvimento (80%) e o de teste (20%).

    É a mesma divisão da versão inicial
    (``train_test_split(test_size=0.2, stratify=y, random_state=42)``):
    o conjunto de teste continua exatamente o mesmo.

    - Estratificada pelo alvo: os dois conjuntos mantêm a proporção de positivos.
    - Semente fixa: chamadas repetidas devolvem sempre as mesmas linhas.

    O teste deve ser usado uma única vez, no fim, com o modelo final.

    Retorna
    -------
    X_dev, X_teste, y_dev, y_teste
        (mesma ordem de ``train_test_split``)
    """
    X = df[ATRIBUTOS]
    y = df[TARGET]

    X_dev, X_teste, y_dev, y_teste = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    return X_dev, X_teste, y_dev, y_teste
