from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):
    """Campos de entrada da rota de predição"""

    model_config = ConfigDict(extra="forbid")

    Age: int = Field(gt=0)
    Sex: Literal["F", "M"]
    ChestPainType: Literal["ASY", "ATA", "NAP", "TA"]
    RestingBP: int = Field(ge=0)
    Cholesterol: int = Field(ge=0)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["LVH", "Normal", "ST"]
    MaxHR: int = Field(gt=0)
    ExerciseAngina: Literal["N", "Y"]
    Oldpeak: float
    ST_Slope: Literal["Down", "Flat", "Up"]


class PredictionResponse(BaseModel):
    """Campos de saída da rota de predição"""
    HeartDisease: Literal[0, 1]
