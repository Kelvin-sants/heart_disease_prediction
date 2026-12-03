"""Caminhos, constantes e nomes de colunas do projeto."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

CAMINHO_DADOS = RAIZ / "notebooks" / "database" / "heart.csv"

DIR_MODELOS = RAIZ / "models"
DIR_REPORTS = RAIZ / "reports"
DIR_FIGURAS = DIR_REPORTS / "figures"
DIR_RESULTADOS = DIR_REPORTS / "results"

CAMINHO_MODELO = DIR_MODELOS / "heart_pipeline.joblib"
CAMINHO_METADADOS = DIR_MODELOS / "metadata.json"

SEED = 42
TEST_SIZE = 0.2

TARGET = "HeartDisease"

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

# Zeros em colesterol e pressão arterial indicam dado faltante
COLUNAS_ZERO_FALTANTE = ["Cholesterol", "RestingBP"]
COLUNAS_NUMERICAS = ["Age", "FastingBS", "MaxHR", "Oldpeak"]
COLUNAS_CATEGORICAS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
