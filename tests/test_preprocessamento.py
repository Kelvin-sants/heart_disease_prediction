"""Testes do pré-processador (src/preprocessamento.py)."""

import unittest

import numpy as np

from src.dados import carregar_dados, separar_desenvolvimento_teste
from src.preprocessamento import construir_preprocessador


class TestPreprocessador(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        df = carregar_dados()
        cls.X_dev, _, _, _ = separar_desenvolvimento_teste(df)

    def test_gera_20_colunas_sem_nan(self):
        prep = construir_preprocessador()
        Xt = prep.fit_transform(self.X_dev)
        self.assertEqual(Xt.shape, (734, 20))
        self.assertFalse(np.isnan(Xt).any())

    def test_imputa_zero_com_mediana_do_treino(self):
        prep = construir_preprocessador()
        Xt = prep.fit_transform(self.X_dev)

        imp = prep.named_transformers_["zero"].named_steps["imp"]
        scaler = prep.named_transformers_["zero"].named_steps["scaler"]

        # a mediana usada é a dos valores não zero do treino
        colesterol = self.X_dev["Cholesterol"]
        mediana_esperada = colesterol[colesterol != 0].median()
        self.assertAlmostEqual(imp.statistics_[0], mediana_esperada)

        # toda linha com colesterol 0 recebe a mediana (já padronizada)
        valor_esperado = (mediana_esperada - scaler.mean_[0]) / scaler.scale_[0]
        linhas_zero = (colesterol == 0).to_numpy()
        self.assertGreater(linhas_zero.sum(), 0)
        np.testing.assert_allclose(Xt[linhas_zero, 0], valor_esperado)

    def test_ajuste_usa_so_os_dados_recebidos(self):
        # ajustado num subconjunto, a mediana é a do subconjunto, não a do
        # desenvolvimento inteiro: o pré-processador só "vê" o que recebe no fit.
        # É isso que, dentro do Pipeline, impede o vazamento entre folds.
        subconjunto = self.X_dev.iloc[:100]
        prep = construir_preprocessador().fit(subconjunto)
        imp = prep.named_transformers_["zero"].named_steps["imp"]

        col = subconjunto["Cholesterol"]
        self.assertAlmostEqual(imp.statistics_[0], col[col != 0].median())

    def test_variante_com_indicador(self):
        # variante (b): 20 colunas + 1 indicadora de colesterol ausente
        prep = construir_preprocessador(indicador_colesterol=True)
        Xt = prep.fit_transform(self.X_dev)
        self.assertEqual(Xt.shape, (734, 21))

        nomes = list(prep.get_feature_names_out())
        self.assertIn("zero__missingindicator_Cholesterol", nomes)
        self.assertNotIn("zero__missingindicator_RestingBP", nomes)


if __name__ == "__main__":
    unittest.main()
