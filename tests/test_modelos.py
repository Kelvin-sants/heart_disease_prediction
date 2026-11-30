"""Testes dos modelos e das funções de avaliação (src/modelos.py, src/avaliacao.py).

São testes rápidos de "encanamento": não rodam a nested CV completa.
"""

import unittest

import numpy as np
from sklearn.model_selection import ParameterGrid

from src.avaliacao import calcular_metricas, criar_folds, pontuacao_positiva
from src.dados import carregar_dados, separar_desenvolvimento_teste
from src.modelos import GRADES, NOMES_MODELOS, construir_pipeline


class TestModelos(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        df = carregar_dados()
        cls.X_dev, _, cls.y_dev, _ = separar_desenvolvimento_teste(df)

    def test_seis_modelos_com_grade(self):
        self.assertEqual(len(NOMES_MODELOS), 6)
        self.assertEqual(set(NOMES_MODELOS), set(GRADES))

    def test_chaves_da_grade_existem_no_pipeline(self):
        # set_params falha se algum nome de hiperparâmetro estiver errado
        for nome in NOMES_MODELOS:
            for combinacao in ParameterGrid(GRADES[nome]):
                with self.subTest(modelo=nome, combinacao=combinacao):
                    construir_pipeline(nome).set_params(**combinacao)

    def test_todos_treinam_e_pontuam(self):
        for nome in NOMES_MODELOS:
            with self.subTest(modelo=nome):
                pipe = construir_pipeline(nome).fit(self.X_dev, self.y_dev)
                score = pontuacao_positiva(pipe, self.X_dev)
                self.assertEqual(score.shape, (734,))
                self.assertTrue(np.isfinite(score).all())

    def test_variante_b_chega_ao_modelo_com_21_colunas(self):
        pipe = construir_pipeline("LogisticRegression", indicador_colesterol=True)
        pipe.fit(self.X_dev, self.y_dev)
        self.assertEqual(pipe.named_steps["modelo"].coef_.shape, (1, 21))

    def test_folds_deterministicos_e_estratificados(self):
        a = [val for _, val in criar_folds().split(self.X_dev, self.y_dev)]
        b = [val for _, val in criar_folds().split(self.X_dev, self.y_dev)]
        for va, vb in zip(a, b):
            np.testing.assert_array_equal(va, vb)
            # cada fold de validação mantém ~55% de positivos
            self.assertAlmostEqual(self.y_dev.iloc[va].mean(), self.y_dev.mean(), delta=0.01)

    def test_calcular_metricas_caso_conhecido(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 0])
        y_score = np.array([0.1, 0.6, 0.9, 0.4])
        m = calcular_metricas(y_true, y_pred, y_score)
        self.assertEqual((m["vn"], m["fp"], m["fn"], m["vp"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["revocacao"], 0.5)
        self.assertAlmostEqual(m["auc"], 0.75)


if __name__ == "__main__":
    unittest.main()
