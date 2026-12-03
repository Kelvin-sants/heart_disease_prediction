"""Pipelines dos modelos e grades de hiperparâmetros."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import SEED
from src.preprocessamento import construir_preprocessador

NOMES_MODELOS = [
    "Dummy",
    "LogisticRegression",
    "KNN",
    "SVC",
    "RandomForest",
    "HistGradientBoosting",
]


def _classificadores():
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        # No sklearn 1.9 o SVC usa decision_function em vez de predict_proba
        "SVC": SVC(kernel="rbf", random_state=SEED),
        "RandomForest": RandomForestClassifier(random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
    }


GRADES = {
    "Dummy": {},
    "LogisticRegression": {
        "modelo__C": [0.01, 0.1, 1, 10],
        "modelo__class_weight": [None, "balanced"],
    },
    "KNN": {
        "modelo__n_neighbors": [5, 11, 15, 21, 31],
        "modelo__weights": ["uniform", "distance"],
    },
    "SVC": {
        "modelo__C": [0.1, 1, 10],
        "modelo__gamma": ["scale", 0.01, 0.1],
        "modelo__class_weight": [None, "balanced"],
    },
    "RandomForest": {
        "modelo__n_estimators": [100, 300],
        "modelo__max_depth": [5, 10, None],
        "modelo__min_samples_leaf": [1, 5],
        "modelo__class_weight": [None, "balanced"],
    },
    "HistGradientBoosting": {
        "modelo__learning_rate": [0.05, 0.1],
        "modelo__max_depth": [3, None],
        "modelo__max_iter": [100, 300],
        "modelo__l2_regularization": [0.0, 1.0],
    },
}


def construir_pipeline(nome, indicador_colesterol=False):
    """Retorna o Pipeline (pré-processamento + classificador)."""
    return Pipeline([
        ("prep", construir_preprocessador(indicador_colesterol=indicador_colesterol)),
        ("modelo", _classificadores()[nome]),
    ])
