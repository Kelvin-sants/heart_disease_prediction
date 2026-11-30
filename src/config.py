"""Configuração central do projeto: caminhos, semente e nomes de colunas.

Tudo o que mais de um notebook precisa saber fica aqui, num lugar só.
Os caminhos são calculados a partir da localização deste arquivo, então
funcionam tanto rodando da raiz do repositório quanto da pasta notebooks/.
"""

from pathlib import Path

# --- Caminhos ---------------------------------------------------------------
# src/config.py -> parent = src/ -> parent = raiz do repositório
RAIZ = Path(__file__).resolve().parent.parent

CAMINHO_DADOS = RAIZ / "notebooks" / "database" / "heart.csv"

DIR_MODELOS = RAIZ / "models"
DIR_REPORTS = RAIZ / "reports"
DIR_FIGURAS = DIR_REPORTS / "figures"
DIR_RESULTADOS = DIR_REPORTS / "results"

# Modelo final salvo (pipeline + limiar) e seus metadados (contrato com a aplicação).
CAMINHO_MODELO = DIR_MODELOS / "heart_pipeline.joblib"
CAMINHO_METADADOS = DIR_MODELOS / "metadata.json"

# --- Reprodutibilidade --------------------------------------------------------
# Mesma semente em divisões, folds e modelos.
SEED = 42

# Fração do conjunto de teste (igual à versão inicial: 20%).
TEST_SIZE = 0.2

# --- Colunas ----------------------------------------------------------------
TARGET = "HeartDisease"

# Atributos de entrada, na ordem em que aparecem no CSV.
ATRIBUTOS = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
]

# Grupos usados pelo pré-processamento (mesmos da versão inicial).
# Zero nessas colunas é fisiologicamente impossível -> tratado como faltante.
COLUNAS_ZERO_FALTANTE = ["Cholesterol", "RestingBP"]
# Numéricas sem zeros impossíveis (FastingBS é binária, mas segue o tratamento original).
COLUNAS_NUMERICAS = ["Age", "FastingBS", "MaxHR", "Oldpeak"]
# Categóricas sem ordem natural -> one-hot.
COLUNAS_CATEGORICAS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
