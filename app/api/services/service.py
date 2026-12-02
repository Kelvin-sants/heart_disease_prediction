from app.api.domain.patient import PatientData, PredictionResult
from app.api.ports.prediction import PredictionPort


class PredictionService:
    def __init__(self, prediction_port: PredictionPort):
        self._prediction_port = prediction_port

    def predict(self, patient: PatientData) -> PredictionResult:
        result = self._prediction_port.predict(patient)
        if result.HeartDisease not in (0, 1):
            raise ValueError("A predição deve ser 0 ou 1")
        if not (0.0 <= result.probability <= 1.0):
            raise ValueError("A probabilidade deve estar entre 0 e 1")
        return result
