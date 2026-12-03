"""Pré-processamento compartilhado (ColumnTransformer)."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import COLUNAS_CATEGORICAS, COLUNAS_NUMERICAS, COLUNAS_ZERO_FALTANTE


def construir_preprocessador(indicador_colesterol=False):
    """Monta o ColumnTransformer para usar dentro do Pipeline de cada modelo."""
    prep_zero = Pipeline([
        ("imp", SimpleImputer(missing_values=0, strategy="median",
                              add_indicator=indicador_colesterol)),
        ("scaler", StandardScaler()),
    ])

    prep_num = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    prep_cat = Pipeline([
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("zero", prep_zero, COLUNAS_ZERO_FALTANTE),
        ("num", prep_num, COLUNAS_NUMERICAS),
        ("cat", prep_cat, COLUNAS_CATEGORICAS),
    ])
