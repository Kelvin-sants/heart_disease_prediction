from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PatientData:
    Age: int
    Sex: str
    ChestPainType: str
    RestingBP: int
    Cholesterol: int
    FastingBS: int
    RestingECG: str
    MaxHR: int
    ExerciseAngina: str
    Oldpeak: float
    ST_Slope: str


@dataclass(frozen=True, slots=True)
class PredictionResult:
    HeartDisease: int
    probability: float
    threshold: float
