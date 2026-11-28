from typing import Protocol

from app.api.domain.patient import PatientData


class PredictionPort(Protocol):
    """Contrato para obter a classe (HeartDisease) prevista para um paciente."""

    def predict(self, patient: PatientData) -> int: #retorna 0 ou 1
        """Prediz a classe (HeartDisease) para um paciente."""
        ...
