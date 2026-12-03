# Suporte à Identificação de Doença Cardíaca

Trabalho final de Inteligência Artificial (DEIN0118). Treinamos e comparamos três modelos que classificam pacientes quanto à presença de doença cardíaca (`HeartDisease`: `0` sem doença, `1` com doença) a partir de 11 dados clínicos. O modelo escolhido é servido por uma API em FastAPI e usado por uma interface web em React.

A aplicação serve de apoio à triagem e não substitui avaliação médica.

<!-- - Link Vídeo: [LINK LINK LINK] -->
- Artigo (formato SBC): [docs/artigo/artigo.pdf](docs/artigo/artigo.pdf)

## Tecnologias

- Modelo: scikit-learn (Regressão Logística com pré-processamento e limiar de decisão no mesmo pipeline), salvo com joblib
- API: Python 3.14, FastAPI, Uvicorn
- Web: React 19, Vite, Nginx (no container)
- Infra: Docker Compose para rodar localmente e Render para o deploy

## Estrutura

```text
heart_disease_prediction/
├── app/
│   ├── api/                           # API FastAPI (rotas /health e /predict)
│   └── web/                           # interface React + Vite
├── models/
│   ├── heart_pipeline.joblib          # pipeline final: pré-processamento + modelo + limiar
│   └── metadata.json                  # versões, faixas de entrada, limiar e métricas
├── notebooks/
│   ├── database/heart.csv             # base de dados (918 pacientes)
│   ├── 01_regressao_logistica.ipynb   # EDA, modelo final e geração do .joblib
│   ├── 02_random_forest.ipynb         # Random Forest
│   └── 03_svm.ipynb                   # SVM (kernel RBF)
├── src/                               # código compartilhado pelos notebooks
├── docs/artigo/                       # artigo SBC (LaTeX e PDF)
├── docker-compose.yml                 # API + web em containers separados
├── Dockerfile.render                  # imagem única para o deploy
├── render.yaml                        # configuração do serviço no Render
└── requirements.txt                   # dependências dos notebooks
```

A API e o front têm READMEs próprios com detalhes de cada parte: [app/api/README.md](app/api/README.md) e [app/web/README.md](app/web/README.md).

## Executando

### Docker Compose

Na raiz do projeto:

```bash
docker compose up --build
```

- Interface: http://localhost:5173
- Swagger da API: http://localhost:8000/docs
- Health check: http://localhost:8000/health

Para parar: `docker compose down`.

### Sem Docker

Requer Python 3.14 e Node.js 22 ou superior.

API, na raiz do projeto:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r app/api/requirements.txt
python -m uvicorn app.api.main:app --reload
```

No Windows, se houver mais de uma versão do Python instalada, crie o ambiente com `py -3.14 -m venv .venv`.

Web, em outro terminal:

```bash
cd app/web
npm install
npm run dev
```

O Vite mostra o endereço no terminal (por padrão http://localhost:5173). A API precisa estar rodando na porta 8000.

Se existir uma pasta `app/web/dist` (gerada por `npm run build`), a API também serve esse build em http://localhost:8000. Ele pode estar desatualizado; durante o desenvolvimento use o endereço do Vite.

### Imagem única (deploy no Render)

O `Dockerfile.render` compila o front e copia o resultado para `app/web/dist`, de onde a própria API serve a interface. Assim tudo roda em um só serviço. O `render.yaml` aponta para esse Dockerfile e usa `/api/health` como health check.

Para testar a imagem localmente:

```bash
docker build -f Dockerfile.render -t heart-risk .
docker run -p 10000:10000 heart-risk
```

A aplicação fica em http://localhost:10000. A porta vem da variável `PORT` (padrão 10000), que o Render define automaticamente.

### Como o front chega na API

O front sempre chama `/api/health` e `/api/predict`. O que muda é quem resolve o prefixo:

| Ambiente | Quem atende `/api/*` |
|---|---|
| `npm run dev` | proxy do Vite remove `/api` e repassa para `127.0.0.1:8000` |
| Docker Compose | Nginx repassa `/api/` para o container `api:8000/` |
| Imagem única / Render | a própria API, que registra as rotas com e sem o prefixo `/api` |

## API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | retorna `{"status": "ok"}` |
| POST | `/predict` | recebe os 11 atributos e devolve a predição |

As duas rotas também respondem em `/api/health` e `/api/predict`. A documentação interativa fica em `/docs`.

Exemplo:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 54, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140,
       "Cholesterol": 239, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 122,
       "ExerciseAngina": "Y", "Oldpeak": 1.5, "ST_Slope": "Flat"}'
```

```json
{"HeartDisease": 1, "probability": 0.9474, "threshold": 0.4172}
```

`probability` é a probabilidade estimada de doença e `threshold` é o limiar usado para decidir a classe.

Validação da entrada (`app/api/http/schemas.py`):

- campos extras são rejeitados e qualquer erro retorna `422`;
- os categóricos aceitam apenas `Sex` (`F`, `M`), `ChestPainType` (`ASY`, `ATA`, `NAP`, `TA`), `RestingECG` (`LVH`, `Normal`, `ST`), `ExerciseAngina` (`N`, `Y`), `ST_Slope` (`Down`, `Flat`, `Up`) e `FastingBS` (`0`, `1`);
- `RestingBP` e `Cholesterol` aceitam `0`, que o pipeline trata como ausente e troca pela mediana do treino.

O código da API é separado em `domain` (dados do paciente e resultado), `ports` (interface de predição), `adapters` (implementação com joblib), `services` e `http` (rotas e schemas). Nos testes, a maioria dos casos usa um adaptador falso; os demais carregam o `.joblib` real para conferir os campos e a predição.

## Modelo

Base: [Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (Kaggle, a partir de bases do UCI), com 918 pacientes anônimos e cerca de 55% de casos positivos.

- Divisão estratificada 80/20 (734 para desenvolvimento, 184 para teste) com `random_state=42`. O teste só é usado na avaliação final.
- O pré-processamento fica dentro do pipeline e é ajustado apenas no treino: zeros em `Cholesterol` e `RestingBP` viram mediana, os numéricos são padronizados e os categóricos passam por one-hot.
- Hiperparâmetros escolhidos por validação cruzada aninhada 5x5.

| Modelo | Hiperparâmetros | AUC (CV 5x5) | Acurácia | Precisão | Revocação | F1 | AUC (teste) |
|---|---|---|---|---|---|---|---|
| Regressão Logística, limiar 0,5 | `C=1` | 0,921 ± 0,035 | 0,886 | 0,886 | 0,912 | 0,899 | 0,933 |
| **Regressão Logística, limiar 0,417** | `C=1` | 0,921 ± 0,035 | 0,880 | 0,857 | 0,941 | 0,897 | 0,933 |
| Random Forest | `n_estimators=100`, `max_depth=10`, `min_samples_leaf=5` | 0,932 ± 0,029 | 0,875 | 0,876 | 0,902 | 0,889 | 0,925 |
| SVM (RBF) | `C=10`, `gamma=0.01`, `class_weight='balanced'` | 0,921 ± 0,035 | 0,886 | 0,901 | 0,892 | 0,897 | 0,939 |

Métricas de teste calculadas nos 184 pacientes separados no início.

Os três ficaram próximos. Ficamos com a Regressão Logística por ser mais fácil de interpretar e gerar probabilidades confiáveis para ajustar o limiar. Como em triagem um falso negativo custa mais que um falso positivo, o limiar foi ajustado nas predições out-of-fold para garantir pelo menos 90% de revocação. Com 0,4172, a revocação no teste foi de 91,2% para 94,1% (de 9 para 6 falsos negativos).

Na prática, a aplicação classifica como `HeartDisease = 1` qualquer caso com probabilidade a partir de 41,7%.

Metodologia completa, análise de erros e discussão estão no [artigo](docs/artigo/artigo.pdf).

## Retreinando o modelo

As dependências dos notebooks ficam no `requirements.txt` da raiz, separadas das da API. Com o ambiente virtual ativo, na raiz do projeto:

```bash
pip install -r requirements.txt
pip install jupyterlab nbconvert
```

Abra os notebooks com `jupyter lab` ou execute pelo terminal:

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/01_regressao_logistica.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/02_random_forest.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/03_svm.ipynb
```

Os notebooks são independentes. Só o `01_regressao_logistica.ipynb` regrava `models/heart_pipeline.joblib` e `models/metadata.json`; a API passa a usar o novo modelo na próxima vez que for iniciada.

## Testes

API, na raiz do projeto:

```bash
pip install -r app/api/requirements-dev.txt
python -m unittest discover -s app/api/tests -v
```

Front-end, em `app/web`:

```bash
npm test
```
