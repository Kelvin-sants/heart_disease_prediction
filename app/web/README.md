# Web

Projeto React com Vite. Execute os comandos dentro de `app/web`:

```bash
npm install
npm run dev
```

O endereço local será informado pelo Vite no terminal.
Para usar o formulário em desenvolvimento, inicie também a API na porta 8000 a partir da raiz do projeto. O Vite encaminha `/api/*` para ela.

O formulário envia os 11 campos de `PatientFeatures` para `POST /api/predict` e apresenta a classificação `HeartDisease` retornada. Enquanto a API não tiver um adapter de predição configurado, ela responde 503 e a tela informa que o modelo está indisponível.

Para gerar a versão de produção:

```bash
npm run build
```

Para testar a conversão dos dados enviados:

```bash
npm test
```

## Docker Compose

Na raiz do projeto, execute `docker compose up --build`. O front ficará em
`http://localhost:5173` e encaminhará chamadas feitas para `/api/*` à API.
Por exemplo, `http://localhost:5173/api/health` acessa a rota `/health` da API.
