# Verificação final: reprodutibilidade e requisitos do enunciado

Este documento registra (1) a reexecução completa do treinamento a partir do repositório e (2) a conferência da parte de treinamento contra os requisitos do enunciado ([trabalho-final-aprendizado-maquina.pdf](trabalho-final-aprendizado-maquina.pdf)). A aplicação, o artigo e o vídeo não são cobertos aqui.

**Verificação feita em 29/11/2026.**

---

## Sumário

1. [Reprodução do treinamento](#1-reprodução-do-treinamento)
2. [Requisitos da Parte 1 (itens 1–8)](#2-requisitos-da-parte-1-itens-18)
3. [Lista de verificação da entrega: "Modelo" (itens 1–5)](#3-lista-de-verificação-da-entrega-modelo-itens-15)
4. [Pontos em aberto](#4-pontos-em-aberto)

---

## 1. Reprodução do treinamento

### 1.1 Como foi feita

- **Ambiente:** Python 3.14, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, shap 0.54.1 (versões do `requirements.txt`).
- **Antes:** uma cópia de `reports/`, `models/` e dos notebooks foi guardada, com o SHA-256 de cada arquivo.
- **Execução:** os notebooks 01 a 04 rodaram do zero e em ordem, a partir da raiz do repositório:

  ```bash
  jupyter nbconvert --execute --to notebook --inplace notebooks/01_eda.ipynb
  jupyter nbconvert --execute --to notebook --inplace notebooks/02_comparacao_modelos.ipynb
  jupyter nbconvert --execute --to notebook --inplace notebooks/03_modelo_final.ipynb
  jupyter nbconvert --execute --to notebook --inplace notebooks/04_interpretacao.ipynb
  python -m unittest discover -s tests -v
  ```

- **Depois:** os hashes foram recalculados e comparados com os de antes.

| Notebook | Tempo de execução | Erros | Avisos (stderr) |
|---|---|---|---|
| `01_eda` | 13 s | 0 | 0 |
| `02_comparacao_modelos` | 105 s | 0 | 0 |
| `03_modelo_final` | 43 s | 0 | 0 |
| `04_interpretacao` | 128 s | 0 | 0 |

Testes automatizados: **27/27 passando**, inclusive os que carregam o modelo regenerado.

### 1.2 Resultado

| Artefato | Antes × depois |
|---|---|
| 42 tabelas em `reports/results/*.csv` | **Idênticas** byte a byte |
| `reports/results/teste_predicoes.csv` (predições do teste) | **Idêntico**. SHA-256 `ea5ea3b8142b8e4d0878b472dc34eb77cf0dfc8dc1318e5c396f5d3ed84f2c59` |
| `models/heart_pipeline.joblib` (modelo final) | **Idêntico** byte a byte. SHA-256 `898692e5328389a791754523681f2c570d62205c1c6b1b3428d18a68cbf632aa` |
| `models/metadata.json` | **Idêntico** (a data de treino registra apenas o dia) |
| 19 de 20 figuras em `reports/figures/` | **Idênticas** byte a byte |
| `interp_shap_beeswarm.png` | Visualmente igual; 0,08% dos pixels diferem (ver abaixo) |
| Notebooks 01, 03 e 04 | Código, textos e saídas textuais idênticos (exceto metadados de execução) |
| Notebook 02 | Idêntico, exceto os tempos de execução impressos (ex.: "2 s" → "1 s") |

**Por que o beeswarm muda.** A função `shap.plots.beeswarm` (shap 0.54.1) sorteia, com o gerador aleatório global do NumPy e sem semente, a ordem em que os pontos são desenhados e um desempate de 10⁻⁶ na posição vertical. Os valores SHAP não mudam: as tabelas `interp_shap_*.csv` são idênticas. Muda só o arranjo de pontos sobrepostos.

**O conjunto de teste.** Reexecutar o notebook 03 recalcula as métricas do teste. Isso não é uma segunda avaliação: o procedimento é determinístico, todas as decisões (modelo, hiperparâmetros, limiar) já estavam fixadas, e o resultado reproduzido é idêntico ao da avaliação única original.

### 1.3 Reprodução em ambiente limpo

Para simular uma máquina nova, o repositório foi copiado para uma pasta separada e um ambiente virtual vazio foi criado com Python 3.14:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install nbconvert==7.17.2
```

Nesse ambiente, os 27 testes passaram e os quatro notebooks rodaram sem erro (11 s, 94 s, 39 s e 128 s). **Todos os arquivos de `reports/` e `models/` saíram idênticos aos do repositório**, inclusive o modelo e as predições do teste, com a mesma exceção do beeswarm descrita acima.

O `requirements.txt` não inclui um executor de notebooks (`nbconvert`, `jupyterlab` ou `notebook`). Por isso ele precisa ser instalado à parte, como no comando acima.

### 1.4 Conferência da documentação

- Todo número decimal citado em `eda.md`, `resultados.md` e `interpretacao.md` foi cruzado automaticamente com os CSVs e com `metadata.json`. Os poucos sem correspondência direta foram recalculados: são valores derivados, como o corte da regra de parcimônia (0,932032 − 0,0285 = 0,9035) e a soma das contribuições SHAP (1,89), ou números do conjunto completo. Todos conferem.
- Matrizes de confusão e contagens de erros conferidas contra `teste_metricas.csv` e `limiar_metricas_oof.csv`.
- Os números do conjunto completo em [metodologia.md](metodologia.md#2-dados) foram recalculados a partir de `heart.csv` e conferem.
- Todos os links, âncoras, figuras e arquivos citados nos documentos existem.

---

## 2. Requisitos da Parte 1 (itens 1–8)

| # | Requisito do enunciado | Situação | Onde está |
|---|---|---|---|
| 1 | **Formulação:** tarefa, alvo, atributos, métrica de sucesso justificada pelo domínio | ✅ | [metodologia.md §1–2](metodologia.md#1-formulação-do-problema): classificação binária de `HeartDisease`, 11 atributos, revocação como métrica principal (falso negativo é o erro grave na triagem) |
| 2 | **Análise exploratória:** classes, ausentes, outliers, correlações, ≥ 2 figuras | ✅ | [eda.md](eda.md) §2–5, 7 figuras `eda_*.png`, 8 tabelas `eda_*.csv`; feita só no desenvolvimento |
| 3 | **Pré-processamento:** limpeza, codificação, normalização, desbalanceamento | ✅ | [metodologia.md §7](metodologia.md#7-pré-processamento): zeros impossíveis → mediana do treino, one-hot, `StandardScaler`; desbalanceamento leve (55/45) tratado com `class_weight` na busca; [eda.md §8](eda.md#8-resumo-achado--decisão) liga cada achado a uma decisão |
| 4 | **Protocolo:** divisão ou CV estratificada, semente fixa, busca documentada | ✅ | [metodologia.md §5](metodologia.md#5-protocolo-experimental): teste estratificado de 184 + validação cruzada aninhada 5×5, `random_state = 42`; grades em [resultados.md §1.2](resultados.md#12-modelos-e-grades-de-hiperparâmetros) e hiperparâmetros por fold em §1.4 |
| 5 | **Comparação:** baseline + ≥ 2 famílias diferentes | ✅ | [resultados.md §1.3](resultados.md#13-desempenho-na-validação-cruzada-aninhada): classe majoritária (piso), Regressão Logística (baseline), k-NN, SVM, Random Forest e HistGradientBoosting |
| 6 | **Avaliação:** F1, precisão, revocação, AUC-ROC e matriz de confusão no teste; média ± dp na CV | ✅ | CV: [resultados.md §1.3](resultados.md#13-desempenho-na-validação-cruzada-aninhada) (média ± dp); teste: [§2.4](resultados.md#24-avaliação-única-no-teste) (limiar ajustado e 0,5, matriz de confusão, ROC, PR, IC 95%) |
| 7 | **Interpretação:** importância, SHAP/LIME ou erros; o que aprendeu e onde falha | ✅ | [interpretacao.md](interpretacao.md): coeficientes, permutação, SHAP, análise de erros, subgrupos e limitações (§8) |
| 8 | **Persistência:** modelo + pipeline de pré-processamento salvos | ✅ | `models/heart_pipeline.joblib` (pré-processamento + Regressão Logística + limiar) e `models/metadata.json`; [resultados.md §2.6](resultados.md#26-persistência) |

**Observações do enunciado para a Parte 1:**

| Observação | Situação | Onde está |
|---|---|---|
| Pré-processamento ajustado só no treino | ✅ | Todo o pré-processamento fica dentro do `Pipeline` e é reajustado em cada fold ([metodologia.md §5.3](metodologia.md#53-garantias-contra-vazamento-de-dados)); verificado por `tests/test_preprocessamento.py` |
| Modelos pré-treinados | Não se aplica | Todos os modelos foram treinados do zero |
| Treinamento reprodutível por notebook ou script | ✅ | Seção 1 deste documento |

---

## 3. Lista de verificação da entrega: "Modelo" (itens 1–5)

| # | Pergunta do enunciado | Resposta | Evidência |
|---|---|---|---|
| 1 | O pré-processamento foi ajustado apenas nos dados de treino? | **Sim** | `ColumnTransformer` dentro do `Pipeline`; o limiar também foi escolhido só com predições OOF do desenvolvimento |
| 2 | Há um baseline e pelo menos dois modelos de famílias diferentes? | **Sim** | Baseline: Regressão Logística (e classe majoritária como piso); quatro famílias comparadas |
| 3 | As métricas foram calculadas no conjunto de teste, separado desde o início? | **Sim** | Teste de 184 separado por `separar_desenvolvimento_teste()` antes de qualquer análise (mesmo da versão inicial, verificado por `tests/test_dados.py`); usado uma única vez com o modelo final |
| 4 | A semente está fixada e o treinamento pode ser reproduzido a partir do repositório? | **Sim** | `random_state = 42` em divisões, folds e modelos; reexecução com resultados idênticos (seção 1) |
| 5 | O modelo final e o pipeline foram salvos em arquivo? | **Sim** | `models/heart_pipeline.joblib` + `models/metadata.json`; `tests/test_modelo_final.py` carrega o arquivo, prevê um paciente de exemplo, confere que o limiar embutido é aplicado e que os metadados batem com o modelo |

---

## 4. Pontos em aberto

Fora do treinamento, mas dependentes dele:

- **Licença do conjunto de dados.** Ainda "a confirmar" em [metodologia.md §2](metodologia.md#2-dados). O enunciado exige citar fonte e licença no artigo.
- **Limitações a levar ao artigo** (seção "Considerações éticas e limitações"): revocação menor em mulheres (0,750 contra 0,923 nos homens, OOF) e o peso de `FastingBS` inflado pelo artefato do colesterol zero (razão de chances 3,57 → 1,31 sem os zeros). Detalhes em [interpretacao.md §8](interpretacao.md#8-vieses-e-limitações-de-generalização).
- **Executor de notebooks fora do `requirements.txt`.** Para reproduzir o treinamento é preciso instalar também `nbconvert` (ou `jupyterlab`), conforme a seção 1.3.
- **Versão do scikit-learn.** O modelo salvo só é garantido com scikit-learn 1.9.1. A aplicação precisa usar a mesma versão (registrada em `metadata.json`).
