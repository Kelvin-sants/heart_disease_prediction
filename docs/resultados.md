# Resultados do treinamento

Este documento reúne os resultados da comparação de modelos e, depois, da avaliação final no conjunto de teste. O protocolo e as justificativas das escolhas estão em [metodologia.md](metodologia.md).

- **Notebooks:**
  - [`notebooks/02_comparacao_modelos.ipynb`](../notebooks/02_comparacao_modelos.ipynb) — comparação de modelos;
  - [`notebooks/03_modelo_final.ipynb`](../notebooks/03_modelo_final.ipynb) — modelo final, limiar, avaliação no teste e persistência.
- **Código:**
  - `src/modelos.py` — modelos e grades;
  - `src/avaliacao.py` — folds, métricas, validação cruzada aninhada, figuras e regra do limiar (`escolher_limiar`).
- **Tabelas:** `reports/results/` (todos os números deste documento vêm delas).
- **Figuras:** `reports/figures/`.
- **Modelo salvo:** `models/heart_pipeline.joblib` + `models/metadata.json`.

---

## Sumário

1. [Comparação de modelos](#1-comparação-de-modelos)
   1. [Protocolo](#11-protocolo)
   2. [Modelos e grades de hiperparâmetros](#12-modelos-e-grades-de-hiperparâmetros)
   3. [Desempenho na validação cruzada aninhada](#13-desempenho-na-validação-cruzada-aninhada)
   4. [Hiperparâmetros escolhidos](#14-hiperparâmetros-escolhidos)
   5. [AUC interna × externa: o otimismo da busca](#15-auc-interna--externa-o-otimismo-da-busca)
   6. [Escolha do modelo](#16-escolha-do-modelo)
   7. [Experimento do colesterol zero](#17-experimento-do-colesterol-zero)
   8. [Limitações desta etapa](#18-limitações-desta-etapa)
2. [Modelo final e avaliação no teste](#2-modelo-final-e-avaliação-no-teste)
   1. [Busca final de hiperparâmetros](#21-busca-final-de-hiperparâmetros)
   2. [Ajuste do limiar de decisão](#22-ajuste-do-limiar-de-decisão)
   3. [Modelo final](#23-modelo-final)
   4. [Avaliação única no teste](#24-avaliação-única-no-teste)
   5. [Validação cruzada × teste](#25-validação-cruzada--teste)
   6. [Persistência](#26-persistência)
   7. [Limitações desta etapa](#27-limitações-desta-etapa)

---

## 1. Comparação de modelos

### 1.1 Protocolo

- **Dados:** apenas o conjunto de desenvolvimento (734 pacientes, 55,3% positivos). O conjunto de teste (184) não foi usado nesta etapa.
- **Validação cruzada aninhada 5×5** ([metodologia, seção 5.2](metodologia.md#52-validação-cruzada-aninhada-nested-cross-validation)):
  - **laço externo:** `StratifiedKFold(5, shuffle=True, random_state=42)`, com ~587 pacientes para treino e ~147 para avaliação em cada fold;
  - **laço interno:** `GridSearchCV` com o mesmo `StratifiedKFold` sobre os ~587, maximizando a **AUC-ROC**; a melhor combinação é retreinada nos ~587 e avaliada nos ~147 do fold externo.
- **Comparações pareadas.** Todos os modelos foram avaliados nos **mesmos 5 folds externos**, então a diferença entre dois modelos pode ser medida fold a fold.
- **Pré-processamento** (variante a: colesterol zero → mediana, sem indicador) dentro do `Pipeline`. Ele é reajustado em cada fold, interno e externo, só com o treino daquele fold.
- **Métricas externas:**
  - acurácia, precisão, revocação e F1 na **decisão padrão** do modelo (probabilidade ≥ 0,5; no SVC, `decision_function` ≥ 0);
  - AUC-ROC.
- **Resumo:** média ± desvio padrão amostral (ddof = 1) das 5 medições externas.

A revocação na decisão padrão **ainda não é a do modelo final**: o limiar será ajustado para revocação ≥ 0,90 ([metodologia, seção 9.3](metodologia.md#93-ajuste-do-limiar-de-decisão)). Nesta etapa, a métrica que decide é a AUC, que não depende do limiar.

### 1.2 Modelos e grades de hiperparâmetros

| Modelo | Hiperparâmetros e valores | Combinações | Por que esses valores |
|---|---|---|---|
| Dummy (piso) | — (classe majoritária) | 1 | Mostra o desempenho de "não aprender nada" |
| LogisticRegression (baseline) | `C` ∈ {0,01; 0,1; 1; 10} · `class_weight` ∈ {None, balanced} | 8 | `C` em escala logarítmica, de regularização forte a fraca |
| KNN | `n_neighbors` ∈ {5, 11, 15, 21, 31} · `weights` ∈ {uniform, distance} | 10 | Ímpares (sem empate); de vizinhança local a suave (√587 ≈ 24 no meio) |
| SVC (RBF) | `C` ∈ {0,1; 1; 10} · `gamma` ∈ {scale; 0,01; 0,1} · `class_weight` | 18 | `gamma="scale"` é o padrão do scikit-learn; os outros dois ficam em torno dele |
| RandomForest | `n_estimators` ∈ {100, 300} · `max_depth` ∈ {5, 10, None} · `min_samples_leaf` ∈ {1, 5} · `class_weight` | 24 | Inclui a configuração da versão inicial (100 árvores, profundidade 5) |
| HistGradientBoosting | `learning_rate` ∈ {0,05; 0,1} · `max_depth` ∈ {3, None} · `max_iter` ∈ {100, 300} · `l2_regularization` ∈ {0; 1} | 16 | Taxa de aprendizado × número de árvores controla o sobreajuste; L2 regulariza |

As grades são pequenas de propósito: com 734 pacientes, grades grandes aumentam o risco de sobreajustar a própria busca.

- **Aleatoriedade:** SVC, RandomForest e HistGradientBoosting usam `random_state=42`. Os demais não têm componente aleatório.
- **`HistGradientBoosting`:** a parada antecipada fica desligada (`early_stopping="auto"` só a ativa acima de 10 000 amostras).
- **`SVC` no scikit-learn 1.9:** ele não oferece `predict_proba` (o parâmetro `probability` foi descontinuado). Por isso a AUC usa `decision_function`, o que não altera o resultado, porque a AUC depende só da ordem dos pacientes.

### 1.3 Desempenho na validação cruzada aninhada

Média ± desvio padrão nos 5 folds externos, ordenado pela AUC (`reports/results/comparacao_resumo.csv`):

| Modelo | AUC-ROC | Revocação | Precisão | F1 | Acurácia |
|---|---|---|---|---|---|
| RandomForest | **0,932 ± 0,029** | 0,882 ± 0,041 | 0,850 ± 0,059 | 0,864 ± 0,034 | 0,846 ± 0,044 |
| HistGradientBoosting | 0,929 ± 0,029 | 0,884 ± 0,020 | 0,874 ± 0,054 | 0,878 ± 0,029 | 0,864 ± 0,037 |
| LogisticRegression | 0,921 ± 0,035 | 0,867 ± 0,020 | 0,861 ± 0,047 | 0,863 ± 0,020 | 0,847 ± 0,028 |
| SVC | 0,921 ± 0,035 | 0,874 ± 0,026 | 0,854 ± 0,048 | 0,863 ± 0,021 | 0,846 ± 0,030 |
| KNN | 0,912 ± 0,034 | 0,899 ± 0,022 | 0,850 ± 0,047 | 0,874 ± 0,032 | 0,856 ± 0,040 |
| Dummy | 0,500 ± 0,000 | 1,000 ± 0,000 | 0,553 ± 0,003 | 0,712 ± 0,003 | 0,553 ± 0,003 |

![AUC e revocação por fold externo](../reports/figures/comparacao_boxplot_auc_revocacao.png)

*Cada ponto é um fold externo; o losango é a média; os bigodes vão do mínimo ao máximo. O Dummy fica fora da figura (AUC 0,5 e revocação 1,0 em todos os folds).*

**Leitura.**

- **Todos os modelos que aprendem ficam muito acima do piso:** AUC de 0,912 a 0,932, contra 0,500 do Dummy.
- **O Dummy mostra por que acurácia e F1 enganam sozinhas.** Prevendo "doente" para todos, ele tem acurácia 0,553, revocação 1,000 e F1 0,712, sem aprender nada. A AUC de 0,5 revela isso.
- **Os cinco modelos estão praticamente empatados.** A diferença de AUC entre o melhor e o pior (0,020) é menor que qualquer desvio padrão (0,029 a 0,035).
- **O fold 2 é o mais difícil para todos os modelos** (AUC de 0,853 a 0,884, contra 0,914 a 0,962 nos outros folds). A dificuldade está nos pacientes daquele fold, não em um modelo específico. É por isso que a comparação pareada (seção 1.6) é mais informativa que comparar as caixas.
- **Nenhum modelo chega a revocação média de 0,90 na decisão padrão** (de 0,867 a 0,899). Isso confirma a necessidade de ajustar o limiar.

AUC por fold externo (`reports/results/comparacao_folds.csv`):

| Fold | LogisticRegression | KNN | SVC | RandomForest | HistGradientBoosting |
|---|---|---|---|---|---|
| 1 | 0,915 | 0,924 | 0,914 | 0,931 | 0,931 |
| 2 | 0,866 | 0,853 | 0,865 | 0,884 | 0,879 |
| 3 | 0,936 | 0,919 | 0,934 | 0,946 | 0,950 |
| 4 | 0,962 | 0,942 | 0,960 | 0,958 | 0,950 |
| 5 | 0,924 | 0,921 | 0,931 | 0,942 | 0,937 |

### 1.4 Hiperparâmetros escolhidos

Em cada fold externo a busca escolhe os seus hiperparâmetros (`reports/results/hiperparametros_por_fold.csv`):

| Modelo | O que a busca escolheu nos 5 folds | Observação |
|---|---|---|
| LogisticRegression | `C = 0,1` nos 5 folds; `class_weight = None` em 4 | Muito estável; `C = 0,1` fica no **meio** da grade |
| KNN | `n_neighbors` de 15 a 31, quase sempre `weights = "distance"` | — |
| SVC | `gamma = 0,01` nos 5 folds; `C = 10` em 4 | Valores na **borda** da grade |
| RandomForest | Combinação diferente em quase todo fold (profundidade 5 ou 10, folha mínima 1 ou 5, com e sem `class_weight`) | Várias combinações quase equivalentes |
| HistGradientBoosting | `learning_rate = 0,05`, `max_depth = 3`, `max_iter = 100` nos 5 folds | Os valores mais conservadores: **borda** da grade |

Escolhas na borda da grade não invalidam a comparação: a validação aninhada mede o procedimento "modelo + esta grade". Elas indicariam que vale estender a grade se o SVC ou o HistGradientBoosting tivessem sido escolhidos.

### 1.5 AUC interna × externa: o otimismo da busca

- **AUC interna** (`best_score_`): a nota com que a busca escolheu a combinação vencedora.
- **AUC externa:** a medida em pacientes que a busca não viu.

Em teoria, a interna tende a ser otimista: ela é o máximo entre várias combinações avaliadas nos mesmos folds.

| Modelo | AUC interna média | AUC externa média | Interna − externa |
|---|---|---|---|
| RandomForest | 0,9260 | 0,9320 | −0,0061 |
| HistGradientBoosting | 0,9259 | 0,9295 | −0,0036 |
| LogisticRegression | 0,9194 | 0,9207 | −0,0014 |
| SVC | 0,9195 | 0,9207 | −0,0012 |
| KNN | 0,9116 | 0,9120 | −0,0004 |

**Resultado.** Nestes dados o otimismo **não apareceu**: em média, a AUC interna ficou ligeiramente *abaixo* da externa em todos os modelos. Dois fatores explicam:

1. As grades são pequenas (8 a 24 combinações), então o efeito de "pegar o máximo" é pequeno.
2. Há um efeito contrário: os modelos internos treinam com ~470 pacientes, e o modelo avaliado no fold externo treina com ~587.

Fold a fold a diferença pode ser grande. No fold 2, por exemplo, a AUC interna ficou entre 0,92 e 0,94 e a externa entre 0,85 e 0,88. A validação aninhada continua sendo o procedimento correto: ela garante uma estimativa sem o viés da busca, sem precisar supor que esse viés é pequeno.

### 1.6 Escolha do modelo

**Critério** ([metodologia, seção 9.2](metodologia.md#92-critério-de-seleção)), definido antes da execução:

1. **Melhor modelo:** maior AUC-ROC média na validação cruzada aninhada.
2. **Parcimônia:** um modelo mais simples com AUC média ≥ (AUC do melhor − 1 desvio padrão do melhor) é preferido.

A ordem de simplicidade usada é LogisticRegression → KNN → SVC → RandomForest → HistGradientBoosting. A Regressão Logística é a mais simples sem ambiguidade (linear, com coeficientes interpretáveis). Entre os demais a ordem é discutível, mas isso não afetou o resultado.

**Aplicação** (`reports/results/comparacao_selecao.csv`):

| Modelo | AUC média | Distância do melhor | Dentro de 1 desvio padrão (corte 0,9035) | Dentro de 1 erro padrão (corte 0,9193) |
|---|---|---|---|---|
| RandomForest | 0,932 | — | (melhor) | (melhor) |
| HistGradientBoosting | 0,929 | 0,003 | sim | sim |
| LogisticRegression | 0,921 | 0,011 | **sim** | **sim** |
| SVC | 0,921 | 0,011 | sim | sim |
| KNN | 0,912 | 0,020 | sim | não |

- **Melhor AUC média:** RandomForest, 0,9320 ± 0,0285. Corte da parcimônia: 0,9320 − 0,0285 = **0,9035**.
- Todos os outros modelos ficam acima do corte. O mais simples entre eles é a **Regressão Logística**.
- **Verificação de robustez.** A regra clássica do "um erro padrão" (Breiman et al., 1984; Hastie, Tibshirani e Friedman, *The Elements of Statistical Learning*, seção 7.10) usa o erro padrão da média (dp/√5), que é menor. O corte sobe para **0,9193**, e a Regressão Logística (0,9207) **continua acima**. A escolha não depende de qual das duas versões se usa.

> **Modelo escolhido: Regressão Logística** (aprovado pela equipe em 29/11/2026). Segue para a busca final de hiperparâmetros, o ajuste do limiar e a avaliação única no teste (seção 2).

**Comparação pareada com o melhor** (`reports/results/comparacao_pareada_auc.csv`). Diferença de AUC em relação ao RandomForest, fold a fold:

| Modelo | Diferença média ± dp | Folds abaixo do RandomForest |
|---|---|---|
| HistGradientBoosting | −0,003 ± 0,005 | 3 de 5 |
| LogisticRegression | −0,011 ± 0,010 | 4 de 5 |
| SVC | −0,011 ± 0,008 | 4 de 5 |
| KNN | −0,020 ± 0,010 | 5 de 5 |

#### Por que a Regressão Logística

1. **É o que o critério definido antes dos resultados indica**, tanto na versão aprovada quanto na versão clássica, mais exigente. Fixar o critério antes impede de escolher o modelo "a posteriori", procurando um argumento a favor de quem ganhou.
2. **A diferença para o melhor está no nível do ruído.** A distância até o RandomForest (0,011) é bem menor que a variação entre folds (~0,03).
3. **Interpretabilidade.** Cada coeficiente se traduz numa razão de chances, então o modelo pode ser auditado por profissionais de saúde. Em decisões de alto impacto, modelos interpretáveis são preferíveis quando o desempenho é equivalente (Rudin, 2019, *Nature Machine Intelligence*).
4. **Estabilidade.** A busca escolheu `C = 0,1` em todos os folds. O RandomForest mudou de combinação quase a cada fold.
5. **Menor exposição ao artefato do colesterol** (seção 1.7). Um modelo linear não consegue isolar o valor imputado; as árvores conseguem.

**Comparação com as alternativas:**
- **SVC:** mesma AUC da Regressão Logística, mas sem probabilidade no scikit-learn 1.9, menos interpretável e com hiperparâmetros na borda da grade. A Regressão Logística o domina.
- **KNN:** menor AUC, fica fora da regra clássica e precisa guardar todo o treino.
- **RandomForest e HistGradientBoosting:** seriam a escolha só se o objetivo fosse a maior AUC possível.

#### O que se perde

- O RandomForest supera a Regressão Logística em 4 dos 5 folds, por 0,011 ± 0,010. A vantagem é pequena, mas razoavelmente consistente.
- Com o limiar ajustado para revocação ≥ 0,90, uma AUC um pouco menor não deve se traduzir em mais falsos negativos, e sim, provavelmente, em uma precisão um pouco menor (mais falsos positivos), o erro de menor custo na triagem.
- Parte da vantagem das árvores pode vir de interações não lineares que um modelo linear não captura. Essa limitação é real e é discutida na interpretação.

### 1.7 Experimento do colesterol zero

Duas variantes passaram pela mesma validação cruzada aninhada, com os mesmos folds e as mesmas grades ([metodologia, seção 7.1](metodologia.md#71-experimento-de-sensibilidade-o-colesterol-zero)):

- **(a)** zero → mediana (modelo final);
- **(b)** zero → mediana + coluna indicadora "colesterol ausente".

O experimento foi feito para os cinco modelos que aprendem. Ele **não participou da escolha do modelo**.

Diferença pareada (b) − (a), média ± dp nos 5 folds (`reports/results/experimento_colesterol.csv`; valores por fold em `experimento_colesterol_folds.csv`):

| Modelo | AUC (a) | AUC (b) | Diferença de AUC | Folds (b) > (a) / (b) < (a) | Diferença de F1 (decisão padrão) |
|---|---|---|---|---|---|
| LogisticRegression | 0,921 ± 0,035 | 0,928 ± 0,040 | +0,007 ± 0,007 | 4 / 1 | +0,009 ± 0,017 |
| KNN | 0,912 ± 0,034 | 0,922 ± 0,039 | +0,010 ± 0,010 | 5 / 0 | −0,001 ± 0,009 |
| SVC | 0,921 ± 0,035 | 0,923 ± 0,040 | +0,003 ± 0,006 | 4 / 1 | +0,009 ± 0,015 |
| RandomForest | 0,932 ± 0,029 | 0,931 ± 0,028 | −0,001 ± 0,005 | 3 / 2 | +0,020 ± 0,014 |
| HistGradientBoosting | 0,929 ± 0,029 | 0,933 ± 0,033 | +0,004 ± 0,005 | 3 / 2 | −0,003 ± 0,010 |

![Efeito da indicadora de colesterol ausente](../reports/figures/experimento_colesterol_dif_auc.png)

**Leitura.**

- **O ganho é pequeno em todos os modelos.** A indicadora aumenta a AUC em menos de 0,01, abaixo da variação entre folds. É muito menos do que a associação vista na EDA (89,9% de positivos entre os zeros) faria esperar.
- **No RandomForest a AUC não muda**, embora o F1 na decisão padrão suba nos 5 folds. Sem mudança na AUC, isso indica que a indicadora desloca as probabilidades em relação a 0,5 sem melhorar a ordenação dos pacientes.
- **Hipótese para o pouco efeito nas árvores.** Na variante (a), todo zero vira o mesmo valor, a mediana do treino. No desenvolvimento inteiro essa mediana é **238 mg/dl**, e esse valor passa a reunir **132 pacientes: 129 zeros imputados e só 3 medições reais** (`reports/results/experimento_colesterol_pico_mediana.csv`). Uma árvore isola esse "pico" com dois cortes, o que equivale a recriar a indicadora. Um modelo linear não consegue isolá-lo.
- **A hipótese não explica tudo.** O SVC também não isola o pico e ganha pouco (+0,003). Atributos associados ao colesterol zero também podem carregar parte da informação: na EDA, esse grupo tem 55% de `FastingBS = 1` (contra 16%) e 73% de dor `ASY`.
- **Relação com a escolha do modelo.** Com acesso à indicadora, a Regressão Logística passa de 0,921 para 0,928 e se aproxima do RandomForest (0,932). É compatível com a hipótese de que parte da vantagem das árvores vem do artefato. A hipótese será examinada na interpretação, pelo efeito do colesterol no modelo e pelo desempenho no subgrupo com `Cholesterol = 0`.

**Conclusão.** A variante (a) segue como a do modelo final, como prevê a metodologia. O "ganho" que a indicadora traria é pequeno (menos de 0,01 de AUC) e viria de aprender um provável artefato de coleta.

### 1.8 Limitações desta etapa

- **Cinco folds dão uma estimativa com variância alta.** Os treinos dos folds se sobrepõem, então os desvios padrão subestimam a incerteza real. Diferenças de ~0,01 de AUC não devem ser interpretadas como reais.
- **As grades são pequenas.** Em dois modelos (SVC e HistGradientBoosting) os valores escolhidos ficaram na borda da grade, então o desempenho deles pode estar um pouco subestimado.
- **Revocação na decisão padrão:** as métricas dependentes de limiar desta seção não representam o modelo final, cujo limiar é ajustado na etapa seguinte.
- **A explicação do efeito do colesterol (seção 1.7) é uma hipótese**, ainda não verificada dentro dos modelos.

---

## 2. Modelo final e avaliação no teste

Etapas das seções 5.2, 9.3 e 11 da [metodologia](metodologia.md), na ordem em que foram executadas:

1. busca final de hiperparâmetros;
2. probabilidades *out-of-fold*;
3. limiar;
4. modelo final;
5. **avaliação única no teste**;
6. persistência.

As etapas 1 a 4 usaram só o conjunto de desenvolvimento (734 pacientes). O teste (184) foi lido uma única vez, na etapa 5, com o modelo, os hiperparâmetros e o limiar já fixados.

### 2.1 Busca final de hiperparâmetros

`GridSearchCV` da Regressão Logística em todo o desenvolvimento:

- mesma grade da comparação (`C` ∈ {0,01; 0,1; 1; 10} × `class_weight` ∈ {None, balanced});
- os mesmos 5 folds estratificados (`random_state=42`);
- `scoring="roc_auc"`.

Resultado em `reports/results/modelo_final_busca.csv`:

| `C` | `class_weight` | AUC média ± dp (5 folds) |
|---|---|---|
| **1** | **None** | **0,9220 ± 0,0337** |
| 1 | balanced | 0,9220 ± 0,0333 |
| 10 | None | 0,9218 ± 0,0347 |
| 10 | balanced | 0,9216 ± 0,0343 |
| 0,1 | None | 0,9209 ± 0,0317 |
| 0,1 | balanced | 0,9205 ± 0,0319 |
| 0,01 | balanced | 0,9109 ± 0,0338 |
| 0,01 | None | 0,9108 ± 0,0340 |

**Hiperparâmetros do modelo final: `C = 1`, `class_weight = None`.**

Na validação aninhada (seção 1.4), os 5 folds externos tinham escolhido `C = 0,1`. As duas escolhas são compatíveis:

- **A curva é plana para `C ≥ 0,1`.** As seis combinações ficam entre 0,9205 e 0,9220, uma diferença de ~0,001, contra um desvio padrão de ~0,03 entre folds. Na prática dão o mesmo modelo. Só `C = 0,01`, regularização forte demais, fica claramente abaixo.
- **Há mais dados de treino.** Na validação aninhada, cada busca interna treinava com ~470 pacientes; aqui, com ~587 por fold. Com mais dados, o modelo precisa de menos regularização (`C` maior = regularização mais fraca).
- **O procedimento foi seguido sem ajuste manual.** A estimativa da validação aninhada (AUC 0,921 ± 0,035) continua sendo a estimativa honesta: ela mede o **procedimento** "Regressão Logística + esta busca", e não um valor fixo de `C`. A AUC 0,9220 desta busca não é uma estimativa de desempenho, porque é o máximo entre 8 combinações nos mesmos folds.

### 2.2 Ajuste do limiar de decisão

**Probabilidades *out-of-fold* (OOF).** Com os hiperparâmetros escolhidos, `cross_val_predict` (mesmos 5 folds) deu a cada paciente do desenvolvimento a probabilidade de um modelo que não o viu no treino (`reports/results/modelo_final_oof.csv`). AUC OOF: **0,919**.

**Regra** ([metodologia, seção 9.3](metodologia.md#93-ajuste-do-limiar-de-decisão)), implementada em `escolher_limiar()` (`src/avaliacao.py`) e testada em `tests/test_modelo_final.py`: entre os limiares com **revocação OOF ≥ 0,90**, o de **maior precisão**. Um paciente é classificado como doente quando `probabilidade ≥ limiar`, a mesma regra do `FixedThresholdClassifier`.

> **Limiar escolhido: 0,417** (0,41723). 300 dos 734 limiares possíveis cumprem a meta (curva completa em `reports/results/limiar_curva_oof.csv`).

Métricas OOF no desenvolvimento (`reports/results/limiar_metricas_oof.csv`):

| Limiar | Revocação | Precisão | F1 | Acurácia | VN | FP | FN | VP |
|---|---|---|---|---|---|---|---|---|
| 0,5 (padrão) | 0,867 | 0,859 | 0,863 | 0,847 | 270 | 58 | 54 | 352 |
| **0,417 (ajustado)** | **0,904** | 0,842 | 0,872 | 0,853 | 259 | 69 | **39** | 367 |

![Precisão e revocação em função do limiar e distribuição das probabilidades OOF](../reports/figures/limiar_precisao_revocacao_oof.png)

*À esquerda: precisão e revocação OOF para cada limiar; a linha contínua vertical é o limiar ajustado e a pontilhada é 0,5. À direita: probabilidades OOF por classe real.*

**Leitura.**

- **Por que não 0,5.** Esse valor não tem nada de especial para o problema. Em 0,5 o modelo deixa escapar 54 dos 406 doentes do desenvolvimento (revocação 0,867), abaixo da meta clínica.
- **A troca.** Baixar o limiar para 0,417 recupera **15 doentes** (54 → 39 falsos negativos) ao custo de **11 alarmes falsos a mais** (58 → 69). Na triagem, o falso negativo é o erro grave ([metodologia, seção 1](metodologia.md#1-formulação-do-problema)).
- **Onde ficam os erros.** A maioria dos pacientes recebe probabilidade perto de 0 ou de 1. As classes se misturam na faixa intermediária (~0,2 a 0,8), e é só nela que o limiar faz diferença.
- **O limiar fica na borda da meta.** A regra pega o maior limiar que ainda cumpre revocação ≥ 0,90. A revocação OOF fica em 0,904, e dois limiares acima ela já seria 0,899. A meta é garantida **no desenvolvimento**. Em pacientes novos, a revocação pode ficar um pouco acima ou abaixo de 0,90 por variação amostral.

### 2.3 Modelo final

`FixedThresholdClassifier(estimator=Pipeline(pré-processamento → LogisticRegression(C=1)), threshold=0,41723, response_method="predict_proba")`, treinado nos **734 pacientes** do desenvolvimento.

- `predict_proba` devolve a probabilidade estimada de doença;
- `predict` devolve 1 quando essa probabilidade é ≥ 0,417.

Um único objeto faz imputação, padronização, one-hot, modelo e limiar. A aplicação não precisa reimplementar nada.

### 2.4 Avaliação única no teste

Teste: 184 pacientes (102 com doença, 82 sem), nunca usados antes. Métricas no limiar do modelo final e, para mostrar o efeito do ajuste, em 0,5 (`reports/results/teste_metricas.csv`).

| Limiar | Revocação | Precisão | F1 | Acurácia | AUC-ROC | VN | FP | FN | VP |
|---|---|---|---|---|---|---|---|---|---|
| 0,5 (padrão) | 0,912 | 0,886 | 0,899 | 0,886 | 0,933 | 70 | 12 | 9 | 93 |
| **0,417 (modelo final)** | **0,941** | 0,857 | 0,897 | 0,880 | 0,933 | 66 | 16 | **6** | 96 |

Intervalo de 95% por *bootstrap*: 2000 reamostragens dos 184 pacientes, com as mesmas predições e sem retreinar (`reports/results/teste_metricas_ic95.csv`). O intervalo só descreve a incerteza e não foi usado em nenhuma decisão.

| Métrica (limiar 0,417) | Valor | IC 95% |
|---|---|---|
| Revocação | 0,941 | 0,891 – 0,981 |
| Precisão | 0,857 | 0,794 – 0,922 |
| F1 | 0,897 | 0,854 – 0,937 |
| Acurácia | 0,880 | 0,832 – 0,924 |
| AUC-ROC | 0,933 | 0,895 – 0,966 |

![Matrizes de confusão no teste](../reports/figures/teste_matriz_confusao.png)

![Curva ROC e curva precisão-revocação no teste](../reports/figures/teste_curvas_roc_pr.png)

*Os marcadores indicam os pontos de operação nos limiares 0,5 (círculo) e 0,417 (losango). AP = precisão média, o resumo da curva precisão-revocação.*

**Leitura.**

- **A meta clínica foi atingida no teste.** O modelo final detecta **96 dos 102 doentes** (revocação 0,941).
- **O ajuste do limiar funcionou como previsto:** 3 falsos negativos a menos (9 → 6) por 4 falsos positivos a mais (12 → 16). O F1 quase não muda (0,899 → 0,897), porque a troca é de um tipo de erro por outro, com custos clínicos diferentes.
- **Boa ordenação dos pacientes:** AUC 0,933. Os dois pontos de operação ficam no "joelho" da curva ROC, onde ganhar revocação ainda custa poucos falsos positivos.
- **Os intervalos são largos.** Com 102 doentes no teste, cada doente vale ~1 ponto percentual de revocação.

### 2.5 Validação cruzada × teste

`reports/results/comparacao_cv_teste.csv`:

| Fonte | Limiar | Revocação | Precisão | F1 | Acurácia | AUC-ROC |
|---|---|---|---|---|---|---|
| Validação aninhada (734, média ± dp) | 0,5 | 0,867 ± 0,020 | 0,861 ± 0,047 | 0,863 ± 0,020 | 0,847 ± 0,028 | 0,921 ± 0,035 |
| OOF desenvolvimento (734) | 0,5 | 0,867 | 0,859 | 0,863 | 0,847 | 0,919 |
| OOF desenvolvimento (734) | 0,417 | 0,904 | 0,842 | 0,872 | 0,853 | 0,919 |
| Teste (184) | 0,5 | 0,912 | 0,886 | 0,899 | 0,886 | 0,933 |
| **Teste (184)** | **0,417** | **0,941** | **0,857** | **0,897** | **0,880** | **0,933** |

**Leitura.**

- **O teste ficou um pouco acima da validação cruzada** em todas as métricas: AUC 0,933 contra 0,921.
- **A diferença é compatível com variação amostral:**
  - a AUC do teste está dentro da faixa dos 5 folds externos da validação aninhada (0,866 a 0,962) e a menos de 1 desvio padrão da média;
  - o IC 95% da AUC no teste (0,895 a 0,966) contém a estimativa da validação cruzada;
  - o IC 95% da revocação no teste (0,891 a 0,981) contém a revocação OOF (0,904).
- **Não há sinal de vazamento.** Vazamento produziria um desempenho alto de forma sistemática, e o teste foi lido uma única vez, depois de todas as decisões. A explicação mais simples é que estes 184 pacientes são, por acaso, um pouco mais fáceis, como o fold 4 da validação aninhada (AUC 0,962).
- **Qual número usar como desempenho esperado.** A validação cruzada é a estimativa mais robusta porque usa 734 pacientes: AUC 0,921 ± 0,035 e revocação ~0,90 no limiar ajustado. O teste é a **confirmação independente** de que o modelo final generaliza para pacientes que nenhuma etapa viu: AUC 0,933 e revocação 0,941.
- **A revocação OOF no limiar ajustado é otimista por construção:** o limiar foi escolhido para que ela passasse de 0,90 nesses mesmos pacientes. O teste é a medida sem esse viés.

### 2.6 Persistência

| Arquivo | Conteúdo |
|---|---|
| `models/heart_pipeline.joblib` | O `FixedThresholdClassifier` completo: pré-processamento + Regressão Logística + limiar. Recebe um `DataFrame` com as 11 colunas brutas, no formato do CSV. |
| `models/metadata.json` | Contrato com a aplicação. Inclui: versões (Python 3.14.10, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, joblib 1.6.0); hiperparâmetros; limiar e sua regra; colunas, categorias e faixas esperadas; métricas da validação aninhada, OOF e teste; data do treino. |

- **Faixas esperadas.** Os valores numéricos válidos vão do mínimo ao máximo observados no **desenvolvimento**, sem os zeros: idade 29–77, `RestingBP` 92–200, `Cholesterol` 85–603, `MaxHR` 60–202, `Oldpeak` −2,6–5,6. A aplicação pode usá-las para avisar quando uma entrada está fora do que o modelo viu.
- **Zeros.** `Cholesterol = 0` e `RestingBP = 0` continuam aceitos como "faltante" e são substituídos pela mediana do treino (238 e 130).
- **Versão.** Um arquivo `joblib` só é garantido na mesma versão do scikit-learn que o gerou (1.9.1).

**Verificação.**

- No notebook 03, o arquivo salvo é recarregado e reproduz exatamente as probabilidades e decisões do objeto em memória.
- `tests/test_modelo_final.py` verifica que o modelo:
  - carrega;
  - prevê um paciente de exemplo com probabilidade em [0, 1];
  - aceita `Cholesterol = 0`;
  - aplica o limiar 0,417 e não 0,5;
  - tem metadados que batem com o próprio objeto.

### 2.7 Limitações desta etapa

- **Um único conjunto de teste, pequeno.** Os IC 95% têm de ~±4 a ~±7 pontos percentuais. As métricas do teste confirmam a validação cruzada, mas não a substituem.
- **O limiar foi escolhido em modelos treinados com ~587 pacientes e é aplicado a um modelo treinado com 734.** Com a Regressão Logística, que é estável, a diferença nas probabilidades deve ser pequena.
- **Os hiperparâmetros e o limiar usam os mesmos 5 folds**, o que deixa as métricas OOF levemente otimistas. Com uma busca de 8 combinações e uma curva plana, o efeito é pequeno, e o teste não tem esse viés.
- **A meta de revocação ≥ 0,90 é garantida apenas no desenvolvimento.** O limiar fica na borda da meta, e em outra amostra a revocação pode ficar abaixo de 0,90.
- **Generalização.** Teste e desenvolvimento vêm da mesma base combinada. O desempenho em outros hospitais ou populações não foi avaliado ([metodologia, seção 2](metodologia.md#2-dados)). A interpretação do modelo, os erros e os subgrupos (sexo, colesterol zero) estão em [interpretacao.md](interpretacao.md).
