"""Os seis modelos comparados e suas grades de hiperparâmetros (seção 8 da metodologia).

Cada modelo é montado num Pipeline com duas etapas:

    "prep"   -> o ColumnTransformer de src/preprocessamento.py
    "modelo" -> o classificador

Por isso as chaves das grades começam com ``modelo__`` (é assim que o
GridSearchCV chega a um parâmetro dentro do Pipeline).

As grades são pequenas de propósito. Com 734 pacientes, uma grade grande
aumenta a chance de a busca "decorar" os folds internos (sobreajuste da
própria busca) e torna a estimativa menos estável.
"""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import SEED
from src.preprocessamento import construir_preprocessador

# Ordem de apresentação nas tabelas e figuras: piso, baseline e depois os
# demais do mais simples de explicar ao mais complexo.
NOMES_MODELOS = [
    "Dummy",
    "LogisticRegression",
    "KNN",
    "SVC",
    "RandomForest",
    "HistGradientBoosting",
]


def _classificadores():
    """Classificadores com os parâmetros fixos (os que NÃO entram na busca)."""
    return {
        # Piso: sempre prevê a classe majoritária (positivo, 55%). AUC = 0,5.
        "Dummy": DummyClassifier(strategy="most_frequent"),
        # Baseline linear. max_iter maior só para garantir convergência.
        # lbfgs é determinístico: não precisa de random_state.
        "LogisticRegression": LogisticRegression(max_iter=1000),
        # Baseado em instâncias: não tem aleatoriedade.
        "KNN": KNeighborsClassifier(),
        # Kernel RBF. No sklearn 1.9 o SVC não tem predict_proba
        # (probability está descontinuado): a AUC usa decision_function.
        "SVC": SVC(kernel="rbf", random_state=SEED),
        "RandomForest": RandomForestClassifier(random_state=SEED),
        # early_stopping="auto" só liga com mais de 10 000 amostras: aqui fica
        # desligado e max_iter é de fato o número de árvores.
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
    }


# Grades de hiperparâmetros (valores justificados em docs/resultados.md).
GRADES = {
    "Dummy": {},  # nada a buscar: uma única "combinação"
    "LogisticRegression": {
        # C = 1/força da regularização, em escala logarítmica
        "modelo__C": [0.01, 0.1, 1, 10],
        "modelo__class_weight": [None, "balanced"],
    },
    "KNN": {
        # ímpares evitam empate; de vizinhança local (5) a suave (31)
        "modelo__n_neighbors": [5, 11, 15, 21, 31],
        "modelo__weights": ["uniform", "distance"],
    },
    "SVC": {
        "modelo__C": [0.1, 1, 10],
        # "scale" é o padrão do sklearn; 0,01 e 0,1 ficam em torno dele
        "modelo__gamma": ["scale", 0.01, 0.1],
        "modelo__class_weight": [None, "balanced"],
    },
    "RandomForest": {
        # inclui a configuração da versão inicial (100 árvores, profundidade 5)
        "modelo__n_estimators": [100, 300],
        "modelo__max_depth": [5, 10, None],
        "modelo__min_samples_leaf": [1, 5],
        "modelo__class_weight": [None, "balanced"],
    },
    "HistGradientBoosting": {
        # taxa de aprendizado x número de árvores controla o sobreajuste
        "modelo__learning_rate": [0.05, 0.1],
        "modelo__max_depth": [3, None],
        "modelo__max_iter": [100, 300],
        "modelo__l2_regularization": [0.0, 1.0],
    },
}


def construir_pipeline(nome, indicador_colesterol=False):
    """Pipeline (pré-processamento + classificador), ainda não ajustado.

    Parâmetros
    ----------
    nome : str
        Um dos nomes de ``NOMES_MODELOS``.
    indicador_colesterol : bool
        False = variante (a), a do modelo final; True = variante (b), com a
        coluna indicadora de colesterol ausente (experimento da seção 7.1).
    """
    return Pipeline([
        ("prep", construir_preprocessador(indicador_colesterol=indicador_colesterol)),
        ("modelo", _classificadores()[nome]),
    ])
