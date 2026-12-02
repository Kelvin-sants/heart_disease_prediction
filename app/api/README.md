# API

Na raiz do projeto, instale as dependências e inicie o servidor:

```bash
python -m pip install -r app/api/requirements.txt
python -m uvicorn app.api.main:app --reload
```

A rota de verificação está em `http://127.0.0.1:8000/health`.

Para iniciar com Docker Compose a partir da raiz do projeto:

```bash
docker compose up --build
```

Para executar os testes:

```bash
python -m pip install -r app/api/requirements-dev.txt
python -m unittest discover -s app/api/tests -v
```

`POST /predict` usa o modelo em `models/heart_pipeline.joblib`. O corpo da
requisição deve conter os 11 campos definidos em `models/metadata.json`.
O retorno traz `HeartDisease` (`0` ou `1`), `probability` (probabilidade estimada
de `0` a `1`) e `threshold` (limiar aplicado pelo modelo). O resultado é apenas
apoio à triagem e não substitui avaliação médica.
