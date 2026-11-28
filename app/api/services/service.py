from app.api.domain.patient import PatientData
from app.api.ports.prediction import PredictionPort


class PredictionService:
    def __init__(self, prediction_port: PredictionPort):
        self._prediction_port = prediction_port

    def predict(self, patient: PatientData) -> int:
        prediction = self._prediction_port.predict(patient)
        if prediction not in (0, 1):
            raise ValueError("A predição deve ser 0 ou 1")
        return prediction
