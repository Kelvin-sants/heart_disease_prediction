## Como reproduzir o treinamento

Os notebooks regeneram todas as tabelas, figuras e o modelo salvo, com resultados idênticos aos documentados em [`docs/`](docs/README.md).

**Requisitos:** Python 3.14 e as versões do `requirements.txt`. O modelo salvo exige **scikit-learn 1.9.1**.

```bash
# 1. Ambiente (a partir da raiz do repositório)
python3.14 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install nbconvert==7.17.2        # executor de notebooks

# 2. Testes automatizados
python -m unittest discover -s tests -v

# 3. Treinamento completo, em ordem (cerca de 5 minutos)
for n in 01_eda 02_comparacao_modelos 03_modelo_final 04_interpretacao; do
  jupyter nbconvert --execute --to notebook --inplace notebooks/$n.ipynb
done
```

No Windows, rode os quatro comandos `jupyter nbconvert` um de cada vez, na mesma ordem. Para usar a interface do Jupyter, instale `jupyterlab` e execute os notebooks de cima para baixo.

| Notebook | Etapa | Saídas principais |
|---|---|---|
| `01_eda` | Análise exploratória (só no conjunto de desenvolvimento) | `reports/figures/eda_*`, `reports/results/eda_*` |
| `02_comparacao_modelos` | Seis modelos em validação cruzada aninhada 5×5 | `comparacao_*`, `experimento_colesterol_*` |
| `03_modelo_final` | Busca final, limiar, avaliação única no teste, persistência | `models/heart_pipeline.joblib`, `models/metadata.json`, `teste_*` |
| `04_interpretacao` | Coeficientes, permutação, SHAP, erros e subgrupos | `interp_*` |

A ordem importa: o notebook 04 carrega o modelo salvo pelo 03. A divisão treino/teste e todos os modelos usam `random_state = 42`. O conjunto de teste (184 pacientes) é separado antes de qualquer análise e só é avaliado no notebook 03, com o modelo final já definido.

**Conferência:** depois da execução, `sha256sum reports/results/teste_predicoes.csv` deve dar `ea5ea3b8142b8e4d0878b472dc34eb77cf0dfc8dc1318e5c396f5d3ed84f2c59`. Isso foi verificado no Linux; em outros sistemas podem aparecer diferenças mínimas nas últimas casas decimais. Os detalhes da verificação estão em [`docs/verificacao.md`](docs/verificacao.md).

O notebook `00_versao_inicial.ipynb` é a primeira versão da equipe, mantida como histórico, e não faz parte do fluxo.