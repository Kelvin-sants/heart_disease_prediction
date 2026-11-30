"""Testes do limiar de decisão e do modelo final salvo (T4).

- ``TestEscolherLimiar``: a regra do limiar (src/avaliacao.py) em casos
  pequenos construídos à mão, com a resposta conhecida.
- ``TestModeloSalvo``: o arquivo models/heart_pipeline.joblib carrega, prevê
  e aplica o limiar embutido; o metadata.json bate com o modelo. Esses testes
  são pulados se o notebook 03 ainda não foi executado.

Nenhum teste usa o conjunto de teste: os exemplos vêm do desenvolvimento ou
são montados à mão.
"""

import json
import unittest

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.avaliacao import curva_limiar, escolher_limiar
from src.config import ATRIBUTOS, CAMINHO_METADADOS, CAMINHO_MODELO
from src.dados import carregar_dados, separar_desenvolvimento_teste


class TestEscolherLimiar(unittest.TestCase):

    def test_curva_regra_maior_ou_igual(self):
        # Limiar 0,6: positivos com score >= 0,6 -> {0,6; 0,9} -> 2 VP de 3 positivos
        y = np.array([0, 0, 1, 1, 1])
        s = np.array([0.1, 0.7, 0.3, 0.6, 0.9])
        curva = curva_limiar(y, s).set_index("limiar")
        self.assertAlmostEqual(curva.loc[0.6, "revocacao"], 2 / 3)
        self.assertAlmostEqual(curva.loc[0.6, "precisao"], 2 / 3)

    def test_maior_precisao_entre_os_que_cumprem_a_meta(self):
        # Limiares que cumprem revocação 1,0: 0,3 (precisão 3/4) e 0,1 (3/5).
        # A regra escolhe 0,3; 0,9 tem precisão maior (1,0), mas revocação 1/3.
        y = np.array([0, 0, 1, 1, 1])
        s = np.array([0.1, 0.7, 0.3, 0.6, 0.9])
        escolha = escolher_limiar(y, s, revocacao_minima=1.0)
        self.assertAlmostEqual(escolha["limiar"], 0.3)
        self.assertAlmostEqual(escolha["precisao"], 0.75)
        self.assertAlmostEqual(escolha["revocacao"], 1.0)

    def test_empate_de_precisao_fica_com_maior_revocacao(self):
        # Limiar 0,8: 1 VP, 1 FP (precisão 1/2, revocação 1/2).
        # Limiar 0,4: 2 VP, 2 FP (precisão 1/2, revocação 1). Empate -> 0,4.
        y = np.array([0, 1, 0, 1])
        s = np.array([0.4, 0.4, 0.8, 0.8])
        escolha = escolher_limiar(y, s, revocacao_minima=0.5)
        self.assertAlmostEqual(escolha["limiar"], 0.4)
        self.assertAlmostEqual(escolha["revocacao"], 1.0)

    def test_meta_impossivel_gera_erro(self):
        with self.assertRaises(ValueError):
            escolher_limiar(np.array([0, 1]), np.array([0.2, 0.8]), revocacao_minima=1.1)


@unittest.skipUnless(CAMINHO_MODELO.exists() and CAMINHO_METADADOS.exists(),
                     "modelo ainda não salvo: execute notebooks/03_modelo_final.ipynb")
class TestModeloSalvo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.modelo = joblib.load(CAMINHO_MODELO)
        cls.meta = json.loads(CAMINHO_METADADOS.read_text(encoding="utf-8"))
        X_dev, _, _, _ = separar_desenvolvimento_teste(carregar_dados())
        cls.X_dev = X_dev
        # Paciente de exemplo montado à mão, como a aplicação fará
        cls.paciente = pd.DataFrame([{
            "Age": 54, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 130,
            "Cholesterol": 250, "FastingBS": 0, "RestingECG": "Normal",
            "MaxHR": 150, "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up",
        }])[ATRIBUTOS]

    def test_preve_paciente_de_exemplo(self):
        proba = self.modelo.predict_proba(self.paciente)
        self.assertEqual(proba.shape, (1, 2))
        self.assertTrue(0.0 <= proba[0, 1] <= 1.0)
        self.assertAlmostEqual(proba[0].sum(), 1.0)
        self.assertIn(self.modelo.predict(self.paciente)[0], (0, 1))

    def test_aceita_colesterol_zero(self):
        # Zero = faltante: deve ser imputado, não quebrar a previsão
        paciente = self.paciente.assign(Cholesterol=0)
        self.assertTrue(np.isfinite(self.modelo.predict_proba(paciente)).all())

    def test_predict_aplica_o_limiar_embutido(self):
        proba = self.modelo.predict_proba(self.X_dev)[:, 1]
        pred = self.modelo.predict(self.X_dev)
        limiar = self.modelo.threshold
        np.testing.assert_array_equal(pred, (proba >= limiar).astype(int))
        # O limiar NÃO é 0,5: os pacientes entre o limiar e 0,5 viram positivos
        entre = (proba >= limiar) & (proba < 0.5)
        self.assertGreater(entre.sum(), 0)
        self.assertTrue((pred[entre] == 1).all())

    def test_metadados_batem_com_o_modelo(self):
        self.assertAlmostEqual(self.meta["limiar"]["valor"], self.modelo.threshold)
        self.assertEqual(self.meta["versoes"]["scikit-learn"], sklearn.__version__)
        self.assertEqual(self.meta["entrada"]["colunas"], ATRIBUTOS)
        lr = self.modelo.estimator_.named_steps["modelo"]
        self.assertEqual(self.meta["modelo"]["hiperparametros"]["C"], lr.C)
        self.assertEqual(self.meta["modelo"]["hiperparametros"]["class_weight"], lr.class_weight)


if __name__ == "__main__":
    unittest.main()
