from typing import Protocol

from app.api.domain.patient import PatientData, PredictionResult


class PredictionPort(Protocol):
    """Contrato para obter a predição (classe, probabilidade e limiar) para um paciente."""

    def predict(self, patient: PatientData) -> PredictionResult:
        """Prediz a classe e a probabilidade de doença cardíaca para um paciente."""
        ...
