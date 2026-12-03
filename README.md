# Predição de Doença Cardíaca

Trabalho final da disciplina de Inteligência Artificial (DEIN0118). A ideia do projeto é treinar e comparar modelos de classificação binária para estimar o risco de doença cardíaca (`HeartDisease`: `0` = sem doença, `1` = com doença) a partir de 11 dados clínicos básicos e disponibilizar o modelo escolhido em uma aplicação web funcional.

A aplicação foi pensada como apoio à triagem inicial e não substitui a avaliação de um profissional de saúde.

## Vídeo de demonstração

- Link do vídeo (até 5 minutos): *[inserir link antes da entrega]*

## Estrutura do repositório

```text
heart_disease_prediction/
├── app/
│   ├── api/                          # API em FastAPI que carrega o pipeline salvo
│   └── web/                          # interface web em React + Vite
├── models/
│   ├── heart_pipeline.joblib         # modelo final salvo (Regressão Logística + pré-processamento + limiar)
│   └── metadata.json                 # versões, faixas de entrada e métricas do modelo
├── notebooks/
│   ├── database/heart.csv            # base de dados (918 pacientes)
│   ├── 01_regressao_logistica.ipynb  # análise exploratória, modelo final, análise de erros e persistência
│   ├── 02_random_forest.ipynb        # treinamento, avaliação e importância de atributos (Random Forest)
│   └── 03_svm.ipynb                  # treinamento e avaliação do SVM (kernel RBF)
├── src/
│   ├── config.py                     # caminhos, semente (42) e listas de colunas
│   ├── dados.py                      # leitura do CSV e divisão 80/20 estratificada
│   ├── preprocessamento.py           # ColumnTransformer compartilhado pelos modelos
│   ├── modelos.py                    # pipelines e grades de hiperparâmetros
│   └── avaliacao.py                  # validação cruzada aninhada, métricas e ajuste de limiar
├── docker-compose.yml                # sobe a API e o front-end juntos
├── requirements.txt                  # bibliotecas usadas no treinamento/notebooks
└── README.md
```

## Base de dados e pré-processamento

- **Fonte:** Heart Failure Prediction Dataset (Kaggle / combinação de bases públicas do UCI Machine Learning Repository), com 918 registros anônimos e 11 atributos (`Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`).
- **Divisão dos dados:** 80% para desenvolvimento (734 pacientes; 55,3% positivos) e 20% para teste (184 pacientes; 55,4% positivos), estratificada pelo alvo e com `random_state = 42`. O conjunto de teste só entra na avaliação final.
- **Pré-processamento dentro de `Pipeline` (`src/preprocessamento.py`):** tudo é ajustado só nos dados de treino (ou dentro de cada fold da validação cruzada), evitando vazamento de dados:
  - `Cholesterol` e `RestingBP`: zeros são tratados como dado ausente, preenchidos com a mediana do treino e padronizados (`StandardScaler`).
  - `Age`, `FastingBS`, `MaxHR`, `Oldpeak`: imputação por mediana (caso apareça valor faltante) e padronização (`StandardScaler`).
  - `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`: `OneHotEncoder(handle_unknown="ignore")`.

## Modelos comparados e resultados

Comparamos três modelos de famílias diferentes usando a mesma divisão de dados e validação cruzada aninhada 5x5 no desenvolvimento, além da avaliação final nos 184 pacientes de teste:

| Modelo | Hiperparâmetros escolhidos | AUC-ROC (Validação 5x5) | Acurácia (Teste) | Precisão (Teste) | Revocação (Teste) | F1 (Teste) | AUC-ROC (Teste) |
|---|---|---|---|---|---|---|---|
| Regressão Logística (limiar 0,5) | `C=1`, `class_weight=None` | 0,921 ± 0,035 | 0,886 | 0,886 | 0,912 | 0,899 | 0,933 |
| **Regressão Logística (limiar 0,417)** | `C=1`, `class_weight=None` | **0,921 ± 0,035** | **0,880** | **0,857** | **0,941** | **0,897** | **0,933** |
| Random Forest | `n_estimators=100`, `max_depth=10`, `min_samples_leaf=5` | 0,932 ± 0,029 | 0,875 | 0,876 | 0,902 | 0,889 | 0,925 |
| SVM (kernel RBF) | `C=10`, `gamma=0.01`, `class_weight='balanced'` | 0,921 ± 0,035 | 0,886 | 0,901 | 0,892 | 0,897 | 0,939 |

Os três tiveram desempenho parecido. Salvamos a **Regressão Logística** em `models/heart_pipeline.joblib` por ser mais simples de explicar, gerar probabilidades bem comportadas e facilitar o ajuste do limiar. Como o foco é triagem, ajustamos o limiar nas predições de validação (*out-of-fold*) para atingir pelo menos 90% de revocação; com o limiar `0,4172` (41,7%), a revocação no teste subiu de 91,2% para 94,1% (de 9 para 6 falsos negativos).

Por causa desse ajuste, a aplicação marca `HeartDisease = 1` sempre que a probabilidade estimada for **maior ou igual a 41,7%** (e não 50%, como no corte padrão). Assim, um caso com probabilidade de 42%, por exemplo, já acende o alerta de triagem por segurança, para evitar deixar passar pacientes com risco real.

## Como rodar a aplicação

### Opção 1: Docker Compose (mais simples)

Na raiz do projeto, basta rodar:

```bash
docker compose up --build
```

Depois de subir os containers:
- **Interface Web:** `http://localhost:5173`
- **Documentação da API (Swagger):** `http://localhost:8000/docs`
- **Verificação de saúde da API:** `http://localhost:8000/health`

Para encerrar os containers:

```bash
docker compose down
```

### Opção 2: Rodando localmente (sem Docker)

Você precisa de **Python 3.14** e **Node.js 22+**.

1. **Subir a API** (a partir da raiz do repositório):

```bash
python3.14 -m venv .venv
source .venv/bin/activate                  # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r app/api/requirements.txt
python -m uvicorn app.api.main:app --reload
```

2. **Subir a interface web** (em outro terminal):

```bash
cd app/web
npm install
npm run dev
```

A API carrega diretamente `models/heart_pipeline.joblib` (sem reimplementar pré-processamento) e devolve em `POST /predict` a classe prevista (`HeartDisease`), a probabilidade estimada (`probability`) e o limiar aplicado (`threshold`).

## Como rodar os notebooks de treinamento

Os três notebooks em `notebooks/` são independentes e reproduzem todo o treinamento e a avaliação. Na raiz do projeto, com o ambiente virtual ativo:

```bash
pip install -r requirements.txt
pip install nbconvert jupyterlab
```

Você pode abrir no navegador com `jupyter lab` ou executar direto pelo terminal:

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/01_regressao_logistica.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/02_random_forest.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/03_svm.ipynb
```

Apenas o notebook `01_regressao_logistica.ipynb` regrava `models/heart_pipeline.joblib` e `models/metadata.json`.

## Testes automatizados

- **Testes da API** (a partir da raiz, com `app/api/requirements-dev.txt` instalado):

```bash
python -m unittest discover -s app/api/tests -v
```

- **Testes do front-end** (dentro de `app/web`):

```bash
npm test
```
