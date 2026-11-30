"""Pré-processamento: o mesmo ColumnTransformer da versão inicial.

O pré-processador deve sempre ir DENTRO de um Pipeline junto com o modelo.
Assim, medianas, médias, desvios e categorias são calculados apenas com os
dados de treino de cada ajuste (ou de cada fold da validação cruzada), e
nunca com dados de validação ou teste: isso evita vazamento de dados.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import COLUNAS_CATEGORICAS, COLUNAS_NUMERICAS, COLUNAS_ZERO_FALTANTE


def construir_preprocessador(indicador_colesterol=False):
    """Cria o ColumnTransformer (ainda não ajustado).

    Grupos (iguais à versão inicial, na mesma ordem):

    - ``zero``: Cholesterol, RestingBP -> 0 vira mediana do treino -> padronização.
    - ``num``: Age, FastingBS, MaxHR, Oldpeak -> faltante vira mediana -> padronização.
    - ``cat``: Sex, ChestPainType, RestingECG, ExerciseAngina, ST_Slope -> one-hot.

    Resultado: 20 colunas (2 + 4 + 14 categorias do one-hot).

    Parâmetros
    ----------
    indicador_colesterol : bool
        False (padrão, variante "a", modelo final): zero -> mediana, sem indicador.
        True (variante "b", experimento da seção 7.1 da metodologia): além da
        mediana, adiciona uma coluna 0/1 que marca "valor ausente".

        O ``SimpleImputer`` só cria indicadora para colunas que tiveram faltante
        nos dados de ajuste. No conjunto de desenvolvimento só o Cholesterol tem
        zeros (o único RestingBP = 0 ficou no teste), então a variante (b) gera
        21 colunas: as 20 de sempre + a indicadora de colesterol ausente.
    """
    prep_zero = Pipeline([
        # missing_values=0: o zero é tratado como dado faltante
        ("imp", SimpleImputer(missing_values=0, strategy="median",
                              add_indicator=indicador_colesterol)),
        ("scaler", StandardScaler()),
    ])

    prep_num = Pipeline([
        # hoje não há NaN; o imputador protege contra entradas incompletas
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    prep_cat = Pipeline([
        # handle_unknown="ignore": categoria nova não quebra a previsão
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("zero", prep_zero, COLUNAS_ZERO_FALTANTE),
        ("num", prep_num, COLUNAS_NUMERICAS),
        ("cat", prep_cat, COLUNAS_CATEGORICAS),
    ])
