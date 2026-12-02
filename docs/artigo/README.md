# Artigo SBC: Trabalho Final de IA (DEIN0118, UFMA)

Artigo no modelo SBC Conferences. Os arquivos `sbc-template.sty` e `sbc.bst` não foram alterados: o enunciado proíbe mudar margens, fonte ou espaçamento.

## Estrutura

| Caminho | Conteúdo | Situação |
|---|---|---|
| `artigo.tex` | Arquivo principal: preâmbulo, título, autores e ordem das seções | Falta conferir o título |
| `secoes/00_resumo.tex` | Abstract e Resumo (até 10 linhas cada) | Escrito |
| `secoes/01_introducao.tex` | 1. Introdução | Escrita |
| `secoes/02_fundamentacao.tex` | 2. Fundamentação teórica | Escrita |
| `secoes/03_trabalhos_relacionados.tex` | 3. Trabalhos relacionados e Tabela 1 | Escrita |
| `secoes/04_metodologia.tex` | 4. Metodologia (Figuras 1 a 3, Tabela 2) | Escrita |
| `secoes/05_resultados.tex` | 5. Resultados e discussão (Figuras 4 e 5, Tabelas 3 e 4) | Escrita |
| `secoes/06_aplicacao.tex` | 6. A aplicação (Figuras 6 e 7) | Escrita |
| `secoes/07_etica_limitacoes.tex` | 7. Considerações éticas e limitações | Escrita |
| `secoes/08_conclusao.tex` | 8. Conclusão e trabalhos futuros | Escrita |
| `secoes/09_declaracao_ia.tex` | Declaração de uso de IA (obrigatória) | Escrita (texto da equipe) |
| `referencias.bib` | Bibliografia: entradas com DOI conferidas no Crossref | 25 citadas |
| `figuras/` | Figuras geradas pelos notebooks da `main` e captura da aplicação | 5 imagens |
| `artigo.pdf` | Artigo compilado, para leitura sem LaTeX | Recompilar a cada mudança |

As Figuras 1 (etapas do método) e 6 (arquitetura) são desenhadas em TikZ dentro das próprias seções.

## De onde vêm os números

O artigo segue apenas o que está na `main` (decisão do grupo em 01/12/2026). Todo número das Seções 4 a 8 e do Resumo aparece numa saída ou numa figura destes notebooks:

| No artigo | Origem |
|---|---|
| Figura 2 (classes e zeros) | `notebooks/01_regressao_logistica.ipynb`, célula 4 → `figuras/eda_classes_zeros.png` |
| Valores extremos e medianas | `01_regressao_logistica`, célula 6 |
| Figura 3 (correlações e taxas por categoria) | `01_regressao_logistica`, célula 8 → `figuras/eda_correlacao_categorias.png` |
| Tabela 2 (grades) | `src/modelos.py` (`GRADES`) |
| Tabela 3 (validação cruzada aninhada) | `01_regressao_logistica` célula 10; `02_random_forest` célula 4; `03_svm` célula 4 |
| Busca final, AUC OOF, limiar e OOF a 0,5 e 0,417 | `01_regressao_logistica`, células 12 e 14 |
| Figura 4 (limiar) | `01_regressao_logistica`, célula 15 → `figuras/limiar_oof.png` |
| Tabela 4 (teste) | `01_regressao_logistica` célula 17; `02_random_forest` célula 6; `03_svm` célula 6 |
| Figura 5 (coeficientes) | `01_regressao_logistica`, célula 21 → `figuras/coeficientes_rl.png` |
| Importância no Random Forest | `02_random_forest`, célula 9 |
| Falsos negativos e falsos positivos | `01_regressao_logistica`, célula 23 |
| Seção 6 (aplicação) | `app/`, `docker-compose.yml` e `README.md` da `main` |
| Figura 7 (tela) | Aplicação da `main` rodando localmente, com o paciente do README (58 anos, colesterol 0) → `figuras/aplicacao_tela.png`. A probabilidade na tela (98,5%) é a mesma do notebook 01 |

Se algum notebook for reexecutado e uma saída mudar, os números do artigo precisam ser conferidos de novo.

## Como compilar

Dentro de `docs/artigo`:

```powershell
pdflatex artigo; bibtex artigo; pdflatex artigo; pdflatex artigo
```

No Overleaf, envie esta pasta e defina `artigo.tex` como documento principal. Os arquivos intermediários da compilação (`.aux`, `.log`, `.bbl`, `.blg`) ficam fora do Git pelo `.gitignore` desta pasta. O `artigo.pdf` é versionado e deve ser atualizado sempre que as fontes mudarem.

## Convenções

- Citação entre colchetes: `\cite{chave}` gera "[Autor et al. 2019]".
- Citação narrativa: `\citeonline{chave}` gera "Autor et al. [2019]". O comando é definido em `artigo.tex`.
- `\pendente{...}` marca em cinza o que falta escrever. Antes da entrega, procure por `\pendente` e por `TODO`: não pode sobrar nenhum.
- Metodologia no presente impessoal ("são comparadas"); valores medidos no pretérito ("obteve").

## Pendências

- Título final (`artigo.tex`).
- **Limite de páginas:** o artigo ocupa 11 páginas e 16 linhas, com as referências.
