from dataclasses import asdict, fields
from pathlib import Path

import joblib
import pandas as pd

from app.api.domain.patient import PatientData


class JoblibPredictionAdapter:
    def __init__(self, model_path: Path):
        self._model = joblib.load(model_path)
        expected_fields = [field.name for field in fields(PatientData)]
        model_fields = list(self._model.feature_names_in_)
        if model_fields != expected_fields:
            raise ValueError("Os campos da API não correspondem aos campos do modelo")

    def predict(self, patient: PatientData) -> int:
        features = pd.DataFrame([asdict(patient)], columns=self._model.feature_names_in_)
        return int(self._model.predict(features)[0])
