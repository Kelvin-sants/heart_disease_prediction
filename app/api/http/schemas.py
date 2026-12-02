from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):
    """Os 11 campos de entrada do pipeline treinado, com os nomes originais."""

    model_config = ConfigDict(extra="forbid")

    Age: int = Field(gt=0)
    Sex: Literal["F", "M"]
    ChestPainType: Literal["ASY", "ATA", "NAP", "TA"]
    RestingBP: int = Field(ge=0, description="0 é substituído pela mediana do treino")
    Cholesterol: int = Field(ge=0, description="0 é substituído pela mediana do treino")
    FastingBS: Literal[0, 1]
    RestingECG: Literal["LVH", "Normal", "ST"]
    MaxHR: int = Field(gt=0)
    ExerciseAngina: Literal["N", "Y"]
    Oldpeak: float = Field(allow_inf_nan=False)
    ST_Slope: Literal["Down", "Flat", "Up"]


class PredictionResponse(BaseModel):
    """Campos de saída da rota de predição"""
    HeartDisease: Literal[0, 1]
    probability: float = Field(ge=0.0, le=1.0, description="Probabilidade estimada de doença cardíaca (0 a 1)")
    threshold: float = Field(ge=0.0, le=1.0, description="Limiar de decisão aplicado pelo modelo")
