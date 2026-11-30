"""Testes da divisão desenvolvimento/teste (src/dados.py).

Rodar a partir da raiz do repositório:
    python -m unittest discover -s tests -v
"""

import unittest

from sklearn.model_selection import train_test_split

from src.config import TARGET
from src.dados import carregar_dados, separar_desenvolvimento_teste


class TestDivisao(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = carregar_dados()
        cls.X_dev, cls.X_teste, cls.y_dev, cls.y_teste = separar_desenvolvimento_teste(cls.df)

    def test_dados_completos(self):
        # 918 pacientes, 11 atributos + alvo
        self.assertEqual(self.df.shape, (918, 12))

    def test_tamanhos(self):
        self.assertEqual(len(self.X_dev), 734)
        self.assertEqual(len(self.X_teste), 184)
        self.assertEqual(self.X_dev.shape[1], 11)

    def test_sem_sobreposicao(self):
        # nenhum paciente aparece nos dois conjuntos, e nenhum fica de fora
        idx_dev = set(self.X_dev.index)
        idx_teste = set(self.X_teste.index)
        self.assertEqual(idx_dev & idx_teste, set())
        self.assertEqual(len(idx_dev | idx_teste), len(self.df))

    def test_estratificacao(self):
        # a proporção de positivos fica praticamente igual à do conjunto completo
        prop_total = self.df[TARGET].mean()
        self.assertAlmostEqual(self.y_dev.mean(), prop_total, delta=0.01)
        self.assertAlmostEqual(self.y_teste.mean(), prop_total, delta=0.01)

    def test_deterministico(self):
        # duas chamadas devolvem exatamente as mesmas linhas, na mesma ordem
        X_dev2, X_teste2, _, _ = separar_desenvolvimento_teste(self.df)
        self.assertEqual(list(self.X_dev.index), list(X_dev2.index))
        self.assertEqual(list(self.X_teste.index), list(X_teste2.index))

    def test_igual_a_versao_inicial(self):
        # reproduz o código do notebook 00 diretamente, sem usar src/,
        # e confere que o conjunto de teste é o mesmo
        X = self.df.drop(TARGET, axis=1)
        y = self.df[TARGET]
        _, X_teste_orig, _, _ = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        self.assertEqual(list(self.X_teste.index), list(X_teste_orig.index))


if __name__ == "__main__":
    unittest.main()
