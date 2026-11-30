"""Teste de não regressão: o novo src/ reproduz exatamente a versão inicial.

Refaz o experimento do notebook 00_versao_inicial.ipynb usando src/:
sub-divisão 75/25 do desenvolvimento (treino 550 / validação 184) e
RandomForest(n_estimators=100, max_depth=5, random_state=42).
As métricas de validação precisam ser idênticas às originais
(registradas na saída do notebook 00).
"""

import unittest

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.dados import carregar_dados, separar_desenvolvimento_teste
from src.preprocessamento import construir_preprocessador

# Saída original do notebook 00 (validação, 184 pacientes)
METRICAS_ORIGINAIS = {
    "acuracia": 0.8043,
    "precisao": 0.8173,
    "revocacao": 0.8333,
    "f1": 0.8252,
    "auc": 0.9029,
}
MATRIZ_ORIGINAL = [[63, 19], [17, 85]]


class TestNaoRegressao(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        df = carregar_dados()
        X_dev, _, y_dev, _ = separar_desenvolvimento_teste(df)

        # mesma sub-divisão do notebook 00 (0,25 de 80% = 20% do total)
        X_treino, X_val, y_treino, y_val = train_test_split(
            X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
        )
        cls.tamanhos = (len(X_treino), len(X_val))

        clf = Pipeline([
            ("prep", construir_preprocessador()),
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)),
        ])
        clf.fit(X_treino, y_treino)

        pred = clf.predict(X_val)
        prob = clf.predict_proba(X_val)[:, 1]

        cls.metricas = {
            "acuracia": round(accuracy_score(y_val, pred), 4),
            "precisao": round(precision_score(y_val, pred), 4),
            "revocacao": round(recall_score(y_val, pred), 4),
            "f1": round(f1_score(y_val, pred), 4),
            "auc": round(roc_auc_score(y_val, prob), 4),
        }
        cls.matriz = confusion_matrix(y_val, pred).tolist()

    def test_tamanhos_treino_validacao(self):
        self.assertEqual(self.tamanhos, (550, 184))

    def test_metricas_iguais_as_originais(self):
        self.assertEqual(self.metricas, METRICAS_ORIGINAIS)

    def test_matriz_de_confusao_igual_a_original(self):
        self.assertEqual(self.matriz, MATRIZ_ORIGINAL)


if __name__ == "__main__":
    unittest.main()
