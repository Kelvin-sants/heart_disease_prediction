# Documentação — Predição de risco de doença cardíaca

## Documentos

| documentação | descrição |
|---|---|
| [metodologia.md](metodologia.md) | Descrição do treinamento dos modelos e justificativas metodológicas |
| [eda.md](eda.md) | Achados da análise exploratória e relação com o pré-processamento |
| [resultados.md](resultados.md) | Comparação de modelos (validação cruzada aninhada) e avaliação final no teste | 
| [interpretacao.md](interpretacao.md) | Análise dos atributos, SHAP, análise de erros, subgrupos e vieses |
| [verificacao.md](verificacao.md) | Reexecução completa do treinamento|

### Sobre a pasta `historico/`

- As métricas do Random Forest registradas no guia (validação de 184 pacientes) são reproduzidas exatamente da mesma forma no código atual, isso é verificado pelo teste automatizado `tests/test_nao_regressao.py`.

---

## Estrutura do repositório (parte de treinamento)

```
heart_disease_prediction/
├── notebooks/
│   ├── database/heart.csv           # dados (918 pacientes)
│   ├── 00_versao_inicial.ipynb      # primeira versão
│   ├── 01_eda.ipynb                 # análise exploratória
│   ├── 02_comparacao_modelos.ipynb  # validação cruzada aninhada
│   ├── 03_modelo_final.ipynb        # limiar, teste e persistência
│   └── 04_interpretacao.ipynb       # coeficientes, permutação, SHAP, erros, subgrupos
├── src/
│   ├── config.py                    # caminhos, semente (42), nomes de colunas
│   ├── dados.py                     # carregar_dados(), separar_desenvolvimento_teste()
│   ├── preprocessamento.py          # construir_preprocessador()
│   ├── modelos.py                   # os 6 modelos e as grades de hiperparâmetros
│   └── avaliacao.py                 # folds, métricas, validação cruzada aninhada, figuras, limiar
├── tests/                           # testes automatizados (unittest)
├── models/                          # heart_pipeline.joblib (modelo final) + metadata.json
├── reports/
│   ├── figures/                     # figuras (PNG, 300 dpi)
│   └── results/                     # tabelas de resultados (CSV)
├── docs/                            # esta documentação
└── requirements.txt                 # versões fixas das bibliotecas
```

### O que cada módulo de `src/` garante

| Módulo | Função | Garantia |
|---|---|---|
| `config.py` | Constantes do projeto | Caminhos corretos de qualquer pasta; a mesma semente e as mesmas colunas em todos os notebooks |
| `dados.py` | `separar_desenvolvimento_teste()` | A divisão 80/20 existe em um só lugar: todos os notebooks usam o **mesmo** conjunto de teste, idêntico ao da versão inicial |
| `preprocessamento.py` | `construir_preprocessador()` | O mesmo `ColumnTransformer` da versão inicial (20 colunas); com `indicador_colesterol=True`, a variante com indicador de colesterol ausente (21 colunas) |
| `modelos.py` | `construir_pipeline()`, `GRADES` | Cada modelo é um `Pipeline` pré-processamento → classificador; as grades de hiperparâmetros ficam registradas em um só lugar |
| `avaliacao.py` | `criar_folds()`, `calcular_metricas()`, `nested_cv()`, `escolher_limiar()` | Os mesmos folds estratificados (`random_state=42`) em toda validação cruzada; a mesma definição de métricas para todos os modelos; a regra do limiar (maior precisão com revocação ≥ 0,90) em um só lugar |

---

## Como rodar

### Ambiente

Python 3.14 e as versões do `requirements.txt` (em especial **scikit-learn 1.9.1**, porque o modelo salvo só é garantido na mesma versão):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install nbconvert==7.17.2   # executor de notebooks; para a interface, jupyterlab
```

O `requirements.txt` não inclui um executor de notebooks, por isso a segunda instalação ([verificacao.md, seção 1.3](verificacao.md#13-reprodução-em-ambiente-limpo)).

### Testes

A partir da raiz do repositório:

```bash
python -m unittest discover -s tests -v
```

| Arquivo | O que verifica |
|---|---|
| `test_dados.py` | Divisão com 734/184 pacientes, estratificada, sem sobreposição, determinística e igual à da versão inicial |
| `test_preprocessamento.py` | 20 colunas sem faltantes; zeros imputados com a mediana do **treino**; variante com indicador gera 21 colunas |
| `test_modelos.py` | Toda chave das grades existe no pipeline; os 6 modelos treinam e pontuam; a variante com indicador chega ao modelo com 21 colunas; folds determinísticos e estratificados; métricas num caso conhecido |
| `test_modelo_final.py` | A regra do limiar em casos conhecidos; o modelo salvo carrega, prevê um paciente de exemplo (probabilidade em [0, 1]), aceita `Cholesterol = 0`, aplica o limiar ajustado (e não 0,5) e bate com `metadata.json`. Pulado se o notebook 03 ainda não foi executado |
| `test_nao_regressao.py` | O código de `src/` reproduz exatamente as métricas do Random Forest da versão inicial (Acc 0,8043 · F1 0,8252 · AUC 0,9029 · matriz `[[63, 19], [17, 85]]`) |

### Notebooks

Abrir o Jupyter a partir da raiz do repositório (`jupyter lab` ou `jupyter notebook`) e executar os notebooks **em ordem numérica**, de cima para baixo. Os notebooks 01 a 04 salvam suas figuras em `reports/figures/` e suas tabelas em `reports/results/`.

Para executar todos sem abrir o Jupyter (cerca de 5 minutos no total; o 02 e o 04 levam ~2 min cada):

```bash
for n in 01_eda 02_comparacao_modelos 03_modelo_final 04_interpretacao; do
  jupyter nbconvert --execute --to notebook --inplace notebooks/$n.ipynb
done
```

O notebook 03 regrava `models/heart_pipeline.joblib`; o 04 depende dele, por isso a ordem importa. A reexecução reproduz todas as tabelas e o modelo de forma idêntica ([verificacao.md](verificacao.md)).

O `00_versao_inicial.ipynb` é mantido como registro e não faz parte do fluxo atual. Se for executado, ele grava suas duas figuras (`fig1_*`, `fig2_*`) dentro de `notebooks/`, a pasta do próprio notebook.
