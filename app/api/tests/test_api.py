import json
import tempfile
import unittest
from pathlib import Path

import joblib

from fastapi.testclient import TestClient

from app.api.domain.patient import PatientData, PredictionResult
from app.api.main import app, create_app
from app.api.services.service import PredictionService


PATIENT = {
    "Age": 40,
    "Sex": "M",
    "ChestPainType": "ATA",
    "RestingBP": 140,
    "Cholesterol": 289,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 172,
    "ExerciseAngina": "N",
    "Oldpeak": 0.0,
    "ST_Slope": "Up",
}

MODEL_PATIENT = {
    "Age": 58,
    "Sex": "M",
    "ChestPainType": "ASY",
    "RestingBP": 140,
    "Cholesterol": 0,
    "FastingBS": 1,
    "RestingECG": "Normal",
    "MaxHR": 120,
    "ExerciseAngina": "Y",
    "Oldpeak": 1.5,
    "ST_Slope": "Flat",
}


class FakePredictionPort:
    def __init__(self, result: int, probability: float = 0.85, threshold: float = 0.4172):
        self.result = result
        self.probability = probability
        self.threshold = threshold
        self.received_patient = None

    def predict(self, patient: PatientData) -> PredictionResult:
        self.received_patient = patient
        return PredictionResult(
            HeartDisease=self.result,
            probability=self.probability,
            threshold=self.threshold,
        )


class ApiTest(unittest.TestCase):
    def test_predict_uses_trained_model_with_zero_cholesterol(self):
        response = TestClient(app).post("/predict", json=MODEL_PATIENT)

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["HeartDisease"], 1)
        self.assertTrue(0.0 <= body["probability"] <= 1.0)
        self.assertAlmostEqual(body["threshold"], 0.4172, places=3)

    def test_health(self):
        response = TestClient(create_app()).get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_frontend_api_paths_reach_health_and_prediction(self):
        client = TestClient(create_app(FakePredictionPort(result=1)))

        self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
        self.assertEqual(client.post("/api/predict", json=PATIENT).status_code, 200)

    def test_serves_built_frontend_at_root(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "index.html").write_text("<h1>Interface</h1>", encoding="utf-8")
            client = TestClient(create_app(static_dir=Path(directory)))

            response = client.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertIn("<h1>Interface</h1>", response.text)
            self.assertEqual(client.get("/api/health").json(), {"status": "ok"})

    def test_predict_delegates_patient_to_injected_port(self):
        port = FakePredictionPort(result=1, probability=0.82, threshold=0.4172)
        response = TestClient(create_app(port)).post("/predict", json=PATIENT)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"HeartDisease": 1, "probability": 0.82, "threshold": 0.4172},
        )
        self.assertEqual(port.received_patient, PatientData(**PATIENT))

    def test_predict_returns_503_until_adapter_is_configured(self):
        response = TestClient(create_app()).post("/predict", json=PATIENT)
        self.assertEqual(response.status_code, 503)

    def test_predict_schema_matches_dataset_features(self):
        schema = create_app().openapi()
        request_schema = schema["components"]["schemas"]["PatientFeatures"]
        project_root = Path(__file__).resolve().parents[3]
        metadata = json.loads((project_root / "models" / "metadata.json").read_text(encoding="utf-8"))
        model = joblib.load(project_root / "models" / "heart_pipeline.joblib")
        model_fields = list(model.feature_names_in_)

        self.assertEqual(model_fields, metadata["entrada"]["colunas"])
        self.assertEqual(list(request_schema["properties"]), model_fields)
        self.assertEqual(request_schema["required"], model_fields)
        for name, values in metadata["entrada"]["categoricas"].items():
            self.assertEqual(set(request_schema["properties"][name]["enum"]), set(values))

    def test_predict_rejects_invalid_patient_data(self):
        client = TestClient(create_app(FakePredictionPort(result=0)))
        cases = [
            {key: value for key, value in PATIENT.items() if key != "Age"},
            {**PATIENT, "Unknown": 123},
            {**PATIENT, "Sex": "X"},
        ]
        for patient in cases:
            with self.subTest(patient=patient):
                response = client.post("/predict", json=patient)
                self.assertEqual(response.status_code, 422)

    def test_service_rejects_prediction_outside_binary_classes(self):
        service = PredictionService(FakePredictionPort(result=2))
        with self.assertRaises(ValueError):
            service.predict(PatientData(**PATIENT))


if __name__ == "__main__":
    unittest.main()
