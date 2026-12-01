# Predição de Doença Cardíaca

Trabalho final da disciplina de Inteligência Artificial (DEIN0118). O projeto treina e compara três modelos de classificação binária para estimar o risco de doença cardíaca (`HeartDisease`: `0` = sem doença, `1` = com doença) a partir de 11 dados clínicos básicos.

A ferramenta tem foco em apoio à triagem inicial e não substitui avaliação médica.

## Vídeo de demonstração

- Link do vídeo (até 5 minutos): *[inserir link antes da entrega]*

## Estrutura do repositório

```text
heart_disease_prediction/
├── app/                              # aplicação de interface (em desenvolvimento)
├── models/
│   ├── heart_pipeline.joblib         # modelo final salvo (Regressão Logística + limiar)
│   └── metadata.json                 # metadados, faixas de entrada e métricas do modelo
├── notebooks/
│   ├── database/heart.csv            # base de dados (918 pacientes)
│   ├── 01_regressao_logistica.ipynb  # EDA, baseline/modelo final, análise de erros e persistência
│   ├── 02_random_forest.ipynb        # treinamento, avaliação e importância de atributos (Random Forest)
│   └── 03_svm.ipynb                  # treinamento e avaliação do SVM (kernel RBF)
├── src/
│   ├── config.py                     # caminhos, semente (42) e listas de colunas
│   ├── dados.py                      # leitura do CSV e divisão 80/20 estratificada
│   ├── preprocessamento.py           # ColumnTransformer compartilhado pelos modelos
│   ├── modelos.py                    # pipelines e grades de hiperparâmetros
│   └── avaliacao.py                  # validação cruzada aninhada, métricas e ajuste de limiar
├── requirements.txt                  # bibliotecas e versões exatas
└── README.md
```

## Base de dados e pré-processamento

- **Fonte:** Heart Failure Prediction Dataset (Kaggle / combinação de bases públicas do UCI Machine Learning Repository), contendo 918 registros anônimos (sem dados pessoais identificáveis) e 11 atributos de entrada (`Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`).
- **Divisão dos dados:** 80% para desenvolvimento (734 pacientes; 55,3% positivos) e 20% para teste (184 pacientes; 55,4% positivos), de forma estratificada e com `random_state = 42`. O conjunto de teste fica separado desde o início e só é avaliado no final.
- **Pré-processamento dentro de `Pipeline` (`src/preprocessamento.py`):** todo ajuste de mediana, escala e codificação é feito apenas nos dados de treino (ou dentro de cada fold da validação cruzada), evitando vazamento de dados:
  - `Cholesterol` e `RestingBP`: zeros são impossíveis clinicamente e são tratados como faltantes, substituídos pela mediana do treino e padronizados (`StandardScaler`).
  - `Age`, `FastingBS`, `MaxHR`, `Oldpeak`: imputação por mediana (proteção contra valores ausentes) e padronização (`StandardScaler`).
  - `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`: `OneHotEncoder(handle_unknown="ignore")`.

## Modelos comparados e resultados

Os três modelos (baseline linear + duas famílias diferentes) foram avaliados com a mesma divisão de dados e validação cruzada aninhada 5x5 no conjunto de desenvolvimento, além da avaliação final no conjunto de teste (184 pacientes):

| Modelo | Hiperparâmetros escolhidos | AUC-ROC (Validação 5x5) | Acurácia (Teste) | Precisão (Teste) | Revocação (Teste) | F1 (Teste) | AUC-ROC (Teste) |
|---|---|---|---|---|---|---|---|
| Regressão Logística (limiar 0,5) | `C=1`, `class_weight=None` | 0,921 ± 0,035 | 0,886 | 0,886 | 0,912 | 0,899 | 0,933 |
| **Regressão Logística (limiar 0,417)** | `C=1`, `class_weight=None` | **0,921 ± 0,035** | **0,880** | **0,857** | **0,941** | **0,897** | **0,933** |
| Random Forest | `n_estimators=100`, `max_depth=10`, `min_samples_leaf=5` | 0,932 ± 0,029 | 0,875 | 0,876 | 0,902 | 0,889 | 0,925 |
| SVM (kernel RBF) | `C=10`, `gamma=0.01`, `class_weight='balanced'` | 0,921 ± 0,035 | 0,886 | 0,901 | 0,892 | 0,897 | 0,939 |

### Escolha do modelo final e ajuste de limiar

Os três algoritmos tiveram desempenho próximo. Escolhemos a **Regressão Logística** como modelo final salvo em `models/heart_pipeline.joblib` porque é simples, rápida, gera probabilidades bem calibradas e permite explicar diretamente o peso de cada atributo clínico.

Como se trata de um cenário de triagem, ajustamos o limiar de decisão usando predições *out-of-fold* no desenvolvimento para garantir revocação mínima de 90%. Com o limiar `0,4172`, a revocação no teste subiu de 91,2% para 94,1% (reduzindo os falsos negativos de 9 para 6 em 184 pacientes).

## Como instalar e executar em uma máquina limpa

Requisitos: **Python 3.14** e as versões listadas em `requirements.txt` (o carregamento do modelo salvo exige `scikit-learn==1.9.1`).

### Linux / macOS

```bash
# 1. Clonar o repositório e entrar na pasta
cd heart_disease_prediction

# 2. Criar e ativar o ambiente virtual
python3.14 -m venv .venv
source .venv/bin/activate

# 3. Instalar as dependências
pip install -r requirements.txt
pip install nbconvert jupyterlab   # para executar notebooks via terminal ou navegador
```

### Windows (PowerShell)

```powershell
# 1. Entrar na pasta do projeto
cd heart_disease_prediction

# 2. Criar e ativar o ambiente virtual
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Instalar as dependências
pip install -r requirements.txt
pip install nbconvert jupyterlab
```

### Rodando os notebooks

Os três notebooks em `notebooks/` são independentes e podem ser abertos no Jupyter (`jupyter lab`) ou executados direto pelo terminal:

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/01_regressao_logistica.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/02_random_forest.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/03_svm.ipynb
```

Apenas `01_regressao_logistica.ipynb` regrava `models/heart_pipeline.joblib` e `models/metadata.json`.

## Como carregar o modelo salvo na aplicação (`app/`)

O arquivo `models/heart_pipeline.joblib` já contém o pré-processamento (`ColumnTransformer`), a Regressão Logística treinada e o limiar ajustado (`FixedThresholdClassifier`). Não é necessário reimplementar nenhuma etapa de pré-processamento na interface:

```python
import joblib
import pandas as pd

modelo = joblib.load("models/heart_pipeline.joblib")

paciente = pd.DataFrame([{
    "Age": 58,
    "Sex": "M",
    "ChestPainType": "ASY",
    "RestingBP": 140,
    "Cholesterol": 0,       # 0 é tratado automaticamente pela mediana do treino
    "FastingBS": 1,
    "RestingECG": "Normal",
    "MaxHR": 120,
    "ExerciseAngina": "Y",
    "Oldpeak": 1.5,
    "ST_Slope": "Flat",
}])

probabilidade = modelo.predict_proba(paciente)[0, 1]
classe_prevista = int(modelo.predict(paciente)[0])   # usa o limiar 0,4172 embutido
```

As faixas observadas de entrada, categorias válidas e metadados do modelo estão disponíveis em `models/metadata.json`.
