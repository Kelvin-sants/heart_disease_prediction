# Análise exploratória dos dados

Este documento reúne os achados da análise exploratória (EDA) e mostra como cada um deles sustenta uma decisão de pré-processamento descrita em [metodologia.md](metodologia.md) (seções 6 e 7).

- **Notebook:** [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb)
- **Figuras:** `reports/figures/eda_*.png`
- **Tabelas:** `reports/results/eda_*.csv` (todos os números deste documento vêm delas)

---

## Sumário

1. [Escopo: só o conjunto de desenvolvimento](#1-escopo-só-o-conjunto-de-desenvolvimento)
2. [Balanceamento das classes](#2-balanceamento-das-classes)
3. [Dados faltantes](#3-dados-faltantes)
4. [Outliers](#4-outliers)
5. [Relação dos atributos com o alvo](#5-relação-dos-atributos-com-o-alvo)
6. [O colesterol zero](#6-o-colesterol-zero)
7. [Grupos sub-representados: sexo](#7-grupos-sub-representados-sexo)
8. [Resumo: achado → decisão](#8-resumo-achado--decisão)

---

## 1. Escopo: só o conjunto de desenvolvimento

A EDA usa apenas os **734 pacientes do conjunto de desenvolvimento**. Os 184 do teste são separados pela mesma função usada em todo o projeto (`src/dados.py`) e não são examinados.

**Por quê.** As decisões de pré-processamento saem da EDA. Se o teste participasse dela, essas decisões já teriam sido influenciadas por ele, e a avaliação final deixaria de medir o desempenho em dados realmente novos.

Por isso, os números abaixo diferem um pouco dos da [metodologia (seção 2)](metodologia.md#2-dados), que descrevem o dataset completo (918 pacientes):

| Item | Dataset completo (918) | Desenvolvimento (734) |
|---|---|---|
| Positivos | 508 (55,3%) | 406 (55,3%) |
| `Cholesterol = 0` | 172 (18,7%) | 129 (17,6%) |
| Positivos entre `Cholesterol = 0` | 88,4% | 89,9% |
| Positivos entre os demais | 47,7% | 47,9% |
| `RestingBP = 0` | 1 | 0 (o único caso está no teste) |
| Homens / mulheres | 725 / 193 | 579 / 155 |
| Positivos em homens / mulheres | 63,2% / 25,9% | 62,5% / 28,4% |

Os padrões são os mesmos nos dois recortes.

---

## 2. Balanceamento das classes

![Distribuição do alvo](../reports/figures/eda_distribuicao_classes.png)

| Classe | Pacientes | Proporção |
|---|---|---|
| Sem doença (0) | 328 | 44,7% |
| Com doença (1) | 406 | 55,3% |

*Fonte: `eda_classes.csv`.*

**Achado.** O desbalanceamento é **leve**. A divisão estratificada preservou a proporção do dataset completo.

**Decisões.**
- Não reamostrar (nem SMOTE, nem *undersampling*): não é preciso criar nem descartar pacientes.
- `class_weight="balanced"` entra como hiperparâmetro, e a busca decide se ajuda.
- O `DummyClassifier` (sempre prevê a classe majoritária) acerta ≈ 55%: é o piso que os modelos precisam superar com folga.

---

## 3. Dados faltantes

![Zeros por coluna numérica](../reports/figures/eda_faltantes_zeros.png)

| Coluna | `NaN` | Zeros | Zero é possível? | Positivos entre os zeros |
|---|---|---|---|---|
| `Age` | 0 | 0 | não | — |
| `RestingBP` | 0 | 0 | não | — |
| `Cholesterol` | 0 | **129 (17,6%)** | **não** | **89,9%** |
| `MaxHR` | 0 | 0 | não | — |
| `Oldpeak` | 0 | 304 (41,4%) | sim | 34,5% |

*Fonte: `eda_faltantes.csv`. `FastingBS` é binária: o zero é uma categoria, não um faltante.*

**Achados.**
- Não há nenhum `NaN`, mas há **faltantes disfarçados de zero**. Colesterol sérico zero é fisiologicamente impossível.
- Os zeros do colesterol **não são aleatórios**: 89,9% desses pacientes são positivos, contra 55,3% no geral (detalhes na seção 6).
- O único `RestingBP = 0` do dataset caiu no teste. A regra de imputação continua valendo, porque um paciente novo pode chegar com esse valor.
- Os zeros de `Oldpeak` são valores reais ("sem depressão do segmento ST") e informativos: entre eles a taxa de doença é baixa (34,5%), coerente com a clínica.

**Decisões.**
- Em `Cholesterol` e `RestingBP`, o zero é tratado como faltante e substituído pela **mediana do treino** (`SimpleImputer(missing_values=0, strategy="median")`, dentro do `Pipeline`).
- Os zeros de `Oldpeak` são mantidos como valores.
- Remover as linhas com colesterol zero descartaria 17,6% dos pacientes, e justamente um grupo com perfil próprio.

---

## 4. Outliers

Critério: valor abaixo de Q1 − 1,5·IQR ou acima de Q3 + 1,5·IQR, sendo IQR = Q3 − Q1. No colesterol, os zeros são excluídos antes do cálculo, porque não são medidas.

![Boxplots por classe](../reports/figures/eda_boxplots_numericos.png)

| Atributo | Faixa observada | Limites IQR | Outliers | Positivos entre os outliers |
|---|---|---|---|---|
| `Age` | 29 – 77 | 26 – 82 | 0 | — |
| `RestingBP` | 92 – 200 | 88,5 – 172,5 | 20 (todos altos) | 60,0% |
| `Cholesterol` (sem zeros, *n* = 605) | 85 – 603 | 109,5 – 377,5 | 20 (3 baixos, 17 altos) | 50,0% |
| `MaxHR` | 60 – 202 | 63,5 – 211,5 | 2 (60 e 63) | 100% |
| `Oldpeak` | −2,6 – 5,6 | −2,25 – 3,75 | 13 (1 baixo, 12 altos) | 92,3% |

*Fonte: `eda_outliers_iqr.csv`, `eda_resumo_estatistico.csv`. Há ainda 12 pacientes com `Oldpeak < 0` (elevação do ST), também plausível.*

**Achados.**
- Todos os valores extremos são **clinicamente plausíveis**: hipertensão grave, hipercolesterolemia, depressão acentuada do ST, frequência máxima baixa em paciente limitado. Nenhum parece erro de digitação.
- Alguns são **muito informativos**: 12 dos 13 outliers de `Oldpeak` são positivos.
- Os zeros distorcem o resumo do colesterol: a média é 203,2 mg/dl com eles e 246,6 mg/dl sem eles (mediana de 225 para 238).
- As caixas das duas classes se separam bem em `MaxHR` (menor nos doentes), `Oldpeak` (maior nos doentes) e, um pouco menos, em `Age`. Em `RestingBP` e `Cholesterol` elas quase se sobrepõem.

**Decisão.** **Não remover outliers.** São medidas reais. Removê-los tiraria casos informativos e deixaria o modelo despreparado para pacientes extremos na aplicação. A mediana usada na imputação é robusta a eles, e as árvores não dependem da escala.

---

## 5. Relação dos atributos com o alvo

### 5.1 Atributos numéricos

Correlação de Pearson, com `Cholesterol = 0` tratado como faltante. Com o alvo binário, ela equivale à correlação ponto-bisserial: positiva quando o atributo é maior nos doentes. Mede apenas relações lineares.

![Mapa de calor de correlação](../reports/figures/eda_correlacao.png)

| Atributo | Correlação com o alvo (zero como valor) | Correlação com o alvo (zero como faltante) |
|---|---|---|
| `MaxHR` | −0,41 | −0,41 |
| `Oldpeak` | +0,38 | +0,38 |
| `FastingBS` | +0,26 | +0,26 |
| `Age` | +0,24 | +0,24 |
| `RestingBP` | +0,10 | +0,10 |
| **`Cholesterol`** | **−0,24** | **+0,08** |

*Fonte: `eda_correlacao_alvo.csv`, `eda_correlacao.csv`.*

**Achados.**
- Os numéricos mais associados ao alvo são `MaxHR`, `Oldpeak`, `FastingBS` e `Age`.
- **O colesterol troca de sinal.** Contando os zeros como valor, a correlação é −0,24, o que sugeriria que colesterol alto protege, algo clinicamente absurdo. Tratando o zero como faltante, ela passa a +0,08. O sinal negativo era produzido inteiramente pelos 129 zeros concentrados em doentes.
- Entre os atributos, a maior correlação em módulo é −0,40 (`Age` × `MaxHR`). Não há redundância que justifique remover colunas.

**Decisões.** Confirma o tratamento do zero como faltante. Os 11 atributos são mantidos. A padronização (`StandardScaler`) é necessária porque as escalas são muito diferentes (desvio padrão de 59,7 no colesterol contra 1,06 no `Oldpeak`), o que afetaria Regressão Logística, SVM e k-NN.

### 5.2 Atributos categóricos

![Taxa de positivos por categoria](../reports/figures/eda_taxa_positivos_categorias.png)

| Atributo | Categoria (taxa de positivos, *n*) |
|---|---|
| `ST_Slope` | `Up` 17,9% (313) · `Flat` 83,2% (374) · `Down` 83,0% (47) |
| `ChestPainType` | `ATA` 14,0% (136) · `NAP` 33,5% (155) · `TA` 45,0% (40) · `ASY` 78,7% (403) |
| `ExerciseAngina` | `N` 35,0% (434) · `Y` 84,7% (300) |
| `Sex` | `F` 28,4% (155) · `M` 62,5% (579) |
| `FastingBS` | `0` 48,2% (566) · `1` 79,2% (168) |
| `RestingECG` | `Normal` 51,2% (447) · `LVH` 57,5% (146) · `ST` 66,0% (141) |

*Fonte: `eda_taxas_categorias.csv`. Taxa geral: 55,3%.*

**Achados.**
- `ST_Slope`, `ChestPainType` e `ExerciseAngina` são os atributos que mais separam as classes.
- O grupo **assintomático** (`ASY`) é o de maior risco. Isso é conhecido nessas bases: são pacientes encaminhados ao exame por outros motivos.
- `RestingECG` é o mais fraco, mas ainda varia de 51% a 66%.
- `TA` (*n* = 40) e `ST_Slope = Down` (*n* = 47) são categorias pequenas, com taxas menos precisas.

**Decisão.** One-hot em todas as categóricas, sem descartar nenhuma: não têm ordem natural, e mesmo as mais fracas podem contribuir em interação com outras. `handle_unknown="ignore"` evita erro quando uma categoria rara não aparece no treino de algum fold.

---

## 6. O colesterol zero

![Pacientes com colesterol zero × demais](../reports/figures/eda_colesterol_zero_alvo.png)

| | `Cholesterol = 0` | `Cholesterol > 0` |
|---|---|---|
| Pacientes | 129 | 605 |
| **Com doença** | **89,9%** | **47,9%** |
| Homens | 93,0% | 75,9% |
| Dor `ASY` | 72,9% | 51,1% |
| `FastingBS = 1` | 55,0% | 16,0% |
| `ST_Slope = Flat` | 68,2% | 47,3% |
| Angina no exercício | 48,8% | 39,2% |
| Idade média | 56,6 | 53,3 |
| `MaxHR` médio | 119,5 | 140,0 |

*Fonte: `eda_colesterol_zero.csv`.*

**Achado.** Os pacientes sem colesterol registrado **não são uma amostra aleatória**: formam uma subpopulação mais masculina, com mais dor assintomática, mais glicemia alta e muito mais doença.

**Por que é suspeito.** O dataset une cinco bases de hospitais diferentes. A explicação mais provável é que alguma delas, com população majoritariamente doente, não registrou o colesterol, e o zero foi gravado no lugar de "não medido". Seria um **artefato de coleta**, não um efeito clínico: não ter o exame registrado não causa doença.

**Limitação.** O CSV não informa a base de origem de cada paciente, então essa hipótese **não pode ser verificada** com os dados disponíveis. A diferença em `FastingBS` (55% contra 16%) pode ter a mesma origem e merece atenção quando o modelo der peso a esse atributo.

**Decisões.**
- **Modelo final, variante (a):** zero → mediana, **sem** coluna indicadora. O modelo não recebe a informação "o colesterol estava ausente".
- **Experimento, variante (b):** a mesma imputação com indicadora. A comparação entre (a) e (b) mostra quanto um modelo poderia ganhar explorando o artefato. Um modelo que aprende "sem exame → doente" funcionaria mal num hospital que registra o colesterol de todos os pacientes.
- **Interpretação:** as métricas são reportadas separadamente para `Cholesterol = 0`.

---

## 7. Grupos sub-representados: sexo

![Sexo × alvo](../reports/figures/eda_sexo_alvo.png)

| Sexo | Pacientes | % do total | Sem doença | Com doença | Taxa de doença |
|---|---|---|---|---|---|
| Feminino | 155 | 21,1% | 111 | 44 | 28,4% |
| Masculino | 579 | 78,9% | 217 | 362 | 62,5% |

*Fonte: `eda_taxas_categorias.csv`.*

**Achados.**
- Há **dois desequilíbrios**: poucas mulheres e, entre elas, poucas doentes. O modelo vê apenas 44 mulheres com doença, justamente o grupo em que um falso negativo é mais provável.
- Parte da diferença pode vir do artefato do colesterol: o grupo com `Cholesterol = 0` é 93% masculino.

**Decisões.**
- `Sex` permanece como atributo. Retirá-lo não removeria o viés, porque outros atributos se correlacionam com o sexo.
- O desempenho é **medido separadamente por sexo** na interpretação, com o *n* de cada grupo, e a diferença é discutida como limitação.
- Não há reamostragem por sexo, para não criar pacientes artificiais.

---

## 8. Resumo: achado → decisão

| Achado (desenvolvimento, *n* = 734) | Decisão de pré-processamento ou de análise |
|---|---|
| Classes 55,3% / 44,7%: desbalanceamento leve | Sem reamostragem; `class_weight` como hiperparâmetro; `DummyClassifier` como piso |
| Nenhum `NaN`; 129 `Cholesterol = 0` (17,6%); zero impossível em `Cholesterol` e `RestingBP` | Zero → mediana do treino nessas duas colunas, dentro do `Pipeline` |
| Zeros de `Oldpeak` são valores reais e informativos | Mantidos como valor |
| Outliers plausíveis clinicamente e informativos | Nenhum paciente removido |
| Escalas muito diferentes entre os numéricos | `StandardScaler` |
| A correlação do colesterol com o alvo troca de sinal (−0,24 → +0,08) quando o zero vira faltante | Confirma que o zero não é um valor válido |
| `Cholesterol = 0`: 89,9% de positivos e perfil diferente; origem não verificável | Modelo final sem indicador (a); indicador só como experimento (b); análise do subgrupo na interpretação; discutido como limitação |
| Categóricas fortemente associadas ao alvo e sem ordem natural | One-hot com `handle_unknown="ignore"`; todos os atributos mantidos |
| Mulheres: 21,1% dos pacientes, 28,4% de positivos | `Sex` mantido; métricas por sexo na interpretação; discutido como limitação |

Todas as decisões acima já constavam da [metodologia](metodologia.md#7-pré-processamento). A EDA as confirma com os dados do desenvolvimento, sem nenhuma alteração.
