# Artigo SBC: Trabalho Final de IA (DEIN0118, UFMA)

Artigo no modelo SBC Conferences. Os arquivos `sbc-template.sty` e `sbc.bst` não foram alterados: o enunciado proíbe mudar margens, fonte ou espaçamento.

## Estrutura

| Caminho | Conteúdo | Situação |
|---|---|---|
| `artigo.tex` | Arquivo principal: preâmbulo, título, autores e ordem das seções | Autores preenchidos |
| `secoes/00_resumo.tex` | Abstract e Resumo (até 10 linhas cada) | A escrever por último |
| `secoes/01_introducao.tex` | 1. Introdução | Escrita |
| `secoes/02_fundamentacao.tex` | 2. Fundamentação teórica | Escrita |
| `secoes/03_trabalhos_relacionados.tex` | 3. Trabalhos relacionados e Tabela 1 | Escrita |
| `secoes/04_metodologia.tex` | 4. Metodologia | A escrever |
| `secoes/05_resultados.tex` | 5. Resultados e discussão | A escrever |
| `secoes/06_aplicacao.tex` | 6. A aplicação | A escrever |
| `secoes/07_etica_limitacoes.tex` | 7. Considerações éticas e limitações | A escrever |
| `secoes/08_conclusao.tex` | 8. Conclusão e trabalhos futuros | A escrever |
| `secoes/09_declaracao_ia.tex` | Declaração de uso de IA (obrigatória) | A escrever |
| `referencias.bib` | Bibliografia: entradas com DOI conferidas no Crossref | 20 citadas até aqui |
| `figuras/` | Imagens usadas no artigo | Vazia |
| `artigo.pdf` | Artigo compilado, para leitura sem LaTeX | Recompilar a cada mudança |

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
- Os números dos trabalhos relacionados são os publicados pelos próprios autores. Os números deste trabalho entram quando os experimentos do grupo terminarem.

## Pendências

- Título final (`artigo.tex`).
- Link do repositório (nota de rodapé em `secoes/01_introducao.tex`).
- Contribuições da Introdução, fechamento da síntese e linha "Este trabalho" da Tabela 1 (Seção 3), com os resultados do grupo.
- Na Seção 2, manter só os algoritmos, métricas e técnicas de interpretação que o grupo usar.
- Escrever as Seções 4 a 8, o Resumo/Abstract e a Declaração de uso de IA.
- Respeitar o limite de 8 a 12 páginas, **incluindo as referências**. Hoje as Seções 1 a 3 ocupam cerca de 2,7 páginas.
