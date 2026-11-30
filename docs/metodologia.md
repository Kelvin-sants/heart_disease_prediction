# Metodologia de treinamento — Predição de risco de doença cardíaca

Este documento descreve **como** os modelos são treinados e avaliados e **por que** cada escolha foi feita. Os resultados numéricos ficam em documentos próprios, gerados a partir dos experimentos.

---

## Sumário

1. [Formulação do problema](#1-formulação-do-problema)
2. [Dados](#2-dados)
3. [Ponto de partida](#3-ponto-de-partida)
4. [Visão geral do fluxo](#4-visão-geral-do-fluxo)
5. [Protocolo experimental](#5-protocolo-experimental)
6. [Análise exploratória](#6-análise-exploratória)
7. [Pré-processamento](#7-pré-processamento)
8. [Modelos e busca de hiperparâmetros](#8-modelos-e-busca-de-hiperparâmetros)
9. [Métricas, critério de seleção e limiar de decisão](#9-métricas-critério-de-seleção-e-limiar-de-decisão)
10. [Interpretação e análise de erros](#10-interpretação-e-análise-de-erros)
11. [Persistência do modelo](#11-persistência-do-modelo)
12. [Reprodutibilidade e organização do código](#12-reprodutibilidade-e-organização-do-código)
13. [Registro de decisões](#13-registro-de-decisões)

---

## 1. Formulação do problema

| Item | Definição |
|---|---|
| Domínio | Saúde: triagem de risco de doença cardíaca |
| Tarefa | **Classificação binária** supervisionada |
| Variável-alvo | `HeartDisease`: 1 = presença de doença cardíaca, 0 = ausência |
| Atributos de entrada | 11 atributos clínicos (seção 2) |
| Métrica de sucesso | **Revocação (sensibilidade)** da classe positiva, acompanhada de F1 e AUC-ROC |
| Uso pretendido | Apoio à triagem: sinalizar pacientes que merecem investigação. **Não substitui avaliação médica.** |

**Por que a revocação é a métrica principal.** Numa triagem, os dois tipos de erro custam coisas diferentes:

| Erro | Significado clínico | Consequência |
|---|---|---|
| Falso negativo (FN) | Doente classificado como saudável | Paciente não é encaminhado; a doença segue sem diagnóstico. **Grave.** |
| Falso positivo (FP) | Saudável classificado como doente | Exames adicionais desnecessários. Custo menor e recuperável. |

Por isso o objetivo é **minimizar falsos negativos** (maximizar a revocação) sem deixar a precisão cair a ponto de o modelo virar "todo mundo é doente". Por esse motivo F1 e AUC-ROC são sempre reportados junto com a revocação.

---

## 2. Dados

| Item | Descrição |
|---|---|
| Conjunto | *Heart Failure Prediction Dataset* (fedesoriano), disponível no Kaggle: <https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction> |
| Origem | Combinação de 5 bases clínicas da UCI: Cleveland, Hungarian, Switzerland, Long Beach VA e Stalog |
| Licença | A confirmar na página do conjunto (precisa ser citada no artigo) |
| Tamanho | 918 pacientes, 11 atributos e 1 alvo; 0 linhas duplicadas |
| Classes | 508 positivos (55,3%) / 410 negativos (44,7%) |
| Dados pessoais | Não há identificadores; os dados são anônimos |

| Atributo | Tipo | Descrição |
|---|---|---|
| `Age` | numérico | Idade (anos) |
| `Sex` | categórico | `M` / `F` |
| `ChestPainType` | categórico | Tipo de dor no peito: `TA` (angina típica), `ATA` (atípica), `NAP` (não anginosa), `ASY` (assintomático) |
| `RestingBP` | numérico | Pressão arterial em repouso (mmHg) |
| `Cholesterol` | numérico | Colesterol sérico (mg/dl) |
| `FastingBS` | binário | Glicemia de jejum > 120 mg/dl (1) ou não (0) |
| `RestingECG` | categórico | Eletrocardiograma em repouso: `Normal`, `ST`, `LVH` |
| `MaxHR` | numérico | Frequência cardíaca máxima atingida |
| `ExerciseAngina` | categórico | Angina induzida por exercício: `Y` / `N` |
| `Oldpeak` | numérico | Depressão do segmento ST (pode ser negativa) |
| `ST_Slope` | categórico | Inclinação do segmento ST no pico do exercício: `Up`, `Flat`, `Down` |

### Particularidades conhecidas dos dados

- **Faltantes disfarçados.** Não há `NaN`, mas `Cholesterol = 0` (172 pacientes, 18,7%) e `RestingBP = 0` (1 paciente) são valores fisiologicamente impossíveis. Na prática são dados ausentes.
- **O zero do colesterol não é aleatório.** Entre os pacientes com `Cholesterol = 0`, **88,4%** têm doença, contra **47,7%** dos demais. O padrão sugere um **artefato de coleta**: por exemplo, o exame pode não ter sido registrado em alguma das bases de origem cuja população era majoritariamente doente. Não parece ser um fenômeno clínico. O conjunto não informa de qual base veio cada paciente, então essa hipótese não pode ser verificada diretamente e é tratada como limitação.
- **Desbalanceamento por sexo.** São 725 homens (63,2% positivos) e 193 mulheres (25,9% positivos). Há menos dados femininos para o modelo aprender.

Essas particularidades orientam o pré-processamento (seção 7) e a discussão de vieses (seção 10).

---

## 3. Ponto de partida

O trabalho parte de uma primeira (`notebooks/00_versao_inicial.ipynb`)

**O que foi mantido**, porque estava correto:
- Pré-processamento encapsulado em `ColumnTransformer` dentro de um `Pipeline`, o que evita vazamento de dados.
- Zeros de `Cholesterol` e `RestingBP` tratados como faltantes.
- Divisão estratificada com semente fixa e teste separado desde o início. **O conjunto de teste continua exatamente o mesmo.**

**O que foi ampliado ou corrigido:**

| Lacuna da versão inicial | Como a metodologia resolve |
|---|---|
| Random Forest chamado de "baseline", mas o enunciado define baseline como modelo simples | Regressão Logística como baseline e classe majoritária como piso (seção 8) |
| Um único modelo | Seis modelos de cinco famílias (seção 8) |
| Hiperparâmetros escolhidos à mão | Busca em grade com validação cruzada (seção 5) |
| Avaliação numa única validação de 184 pacientes, sem medida de variabilidade | Validação cruzada estratificada com média ± desvio padrão (seção 5) |
| EDA sem outliers e correlações | EDA completa (seção 6) |
| Métrica de sucesso não definida | Revocação, com limiar ajustado (seção 9) |
| Sem avaliação final, interpretação ou modelo salvo | Seções 9, 10 e 11 |

---

## 4. Visão geral do fluxo

```mermaid
flowchart TD
    A["heart.csv<br/>918 pacientes"] --> B{"Divisão estratificada<br/>random_state = 42"}
    B -->|"80% · 734"| D["Conjunto de desenvolvimento"]
    B -->|"20% · 184"| T[("Conjunto de teste<br/>isolado")]

    D --> E["Análise exploratória"]
    E --> P["Decisões de pré-processamento"]
    P --> N["Comparação de modelos<br/>validação cruzada aninhada"]
    N --> S["Escolha do modelo"]
    S --> G["Busca final de hiperparâmetros<br/>em todo o desenvolvimento"]
    G --> L["Ajuste do limiar de decisão<br/>predições out-of-fold"]
    L --> F["Modelo final<br/>pipeline + limiar"]

    F --> AV["Avaliação única"]
    T --> AV
    AV --> I["Interpretação e<br/>análise de erros"]
    F --> J[["heart_pipeline.joblib"]]

    style T fill:#fde2e2,stroke:#c0392b
    style AV fill:#fde2e2,stroke:#c0392b
    style J fill:#e2f0fd,stroke:#2471a3
```

Em vermelho está tudo o que toca o conjunto de teste: **um único ponto do fluxo**, depois que todas as decisões foram tomadas.

---

## 5. Protocolo experimental

### 5.1 Divisão dos dados

| Conjunto | Tamanho | Uso |
|---|---|---|
| Desenvolvimento | 734 (80%) | EDA, comparação de modelos, busca de hiperparâmetros, ajuste do limiar |
| Teste | 184 (20%) | **Uma** avaliação final do modelo escolhido |

- A divisão é estratificada pelo alvo (mesma proporção de positivos nos dois conjuntos), com `random_state = 42`.
- É a mesma divisão da versão inicial: `train_test_split(test_size=0.2, stratify=y, random_state=42)`.
- Ela é feita por **uma única função** no código, usada por todos os notebooks. Assim é impossível que dois experimentos usem testes diferentes.

**Por que não usar mais uma divisão treino/validação fixa.** Com 184 pacientes na validação, cada paciente vale cerca de 0,54 ponto percentual nas métricas. Uma diferença de 1 ou 2 acertos entre modelos pode ser só sorte da amostra. A validação cruzada usa os 734 pacientes como validação, um fold por vez, e produz uma **média com desvio padrão**. Isso permite saber se uma diferença entre modelos é real.

### 5.2 Validação cruzada aninhada (*nested cross-validation*)

A comparação entre modelos usa dois laços de validação cruzada estratificada (`StratifiedKFold`, 5 folds, `shuffle=True`, `random_state=42`):

```mermaid
flowchart LR
    subgraph EXT["Laço externo · 5 folds · ESTIMA o desempenho"]
        direction TB
        O1["Fold externo k<br/>≈ 587 treino · ≈ 147 validação"]
        subgraph INT["Laço interno · 5 folds sobre os ≈ 587 · ESCOLHE hiperparâmetros"]
            direction TB
            G1["GridSearchCV<br/>cada combinação avaliada por AUC-ROC"] --> B1["Melhor combinação<br/>retreinada nos ≈ 587"]
        end
        O1 --> INT
        B1 --> M1["Métricas no fold externo k<br/>(pacientes nunca vistos pela busca)"]
    end
    M1 --> R["Média ± desvio padrão<br/>das 5 medições"]
```

**Por que aninhada.** Se usarmos os mesmos dados para escolher os hiperparâmetros e para medir o desempenho, o score do melhor modelo fica **otimista**: ele foi escolhido justamente por ter ido bem naqueles dados. No laço aninhado, cada medição externa é feita em pacientes que a busca de hiperparâmetros nunca viu. A estimativa é honesta para o **procedimento completo** ("modelo X com busca de hiperparâmetros"), e é isso que se compara entre famílias. O custo computacional é baixo com 734 pacientes e grades pequenas.

**Depois da comparação**, o modelo escolhido passa por um `GridSearchCV` (5 folds) em **todo** o conjunto de desenvolvimento. Os melhores hiperparâmetros são retreinados nos 734 pacientes e esse passa a ser o modelo final.

### 5.3 Garantias contra vazamento de dados

| Risco de vazamento | Como é evitado |
|---|---|
| Estatísticas de pré-processamento (mediana, média, desvio, categorias) calculadas com dados de validação/teste | Todo o pré-processamento está **dentro** do `Pipeline` e é reajustado em cada fold, só com os dados de treino daquele fold |
| Escolher hiperparâmetros olhando o teste | O teste não participa da busca; a busca usa apenas validação cruzada no desenvolvimento |
| Escolher o limiar de decisão olhando o teste | O limiar é escolhido com predições *out-of-fold* do desenvolvimento (seção 9.3) |
| Decisões de EDA influenciadas pelo teste | A EDA é feita apenas no conjunto de desenvolvimento |
| Remover outliers antes da divisão | Nenhuma linha é removida (seção 7) |
| Avaliar o teste várias vezes e "escolher o melhor" | O teste é usado uma única vez, com o modelo final já definido |

---

## 6. Análise exploratória

Feita **somente no conjunto de desenvolvimento** (734 pacientes). O objetivo é entender os dados e justificar o pré-processamento, não tomar decisões com base no teste.

| Pergunta | Análise | Figura |
|---|---|---|
| As classes estão balanceadas? | Contagem e proporção do alvo | Barras |
| Há dados faltantes? | `NaN` e zeros impossíveis por coluna; taxa de positivos entre os zeros | Barras / tabela |
| Há outliers? | Critério IQR (1,5 × intervalo interquartil) por atributo numérico; plausibilidade clínica | Boxplots por classe |
| Quais atributos se relacionam com o alvo? | Correlação entre numéricos e alvo; taxa de positivos por categoria | Mapa de calor e barras |
| Há grupos sub-representados? | Distribuição e taxa de positivos por sexo | Barras |

Os achados e as figuras ficam em `docs/eda.md`.

---

## 7. Pré-processamento

O pré-processamento é um `ColumnTransformer` aplicado dentro do `Pipeline`. O mesmo objeto é salvo junto com o modelo, então a aplicação usa **exatamente** a mesma transformação do treino.

```mermaid
flowchart LR
    X["11 atributos<br/>brutos"] --> CT
    subgraph CT["ColumnTransformer · ajustado só no treino"]
        direction TB
        Z["Cholesterol, RestingBP<br/>0 → mediana do treino<br/>→ padronização"]
        N["Age, FastingBS, MaxHR, Oldpeak<br/>faltante → mediana<br/>→ padronização"]
        C["Sex, ChestPainType, RestingECG,<br/>ExerciseAngina, ST_Slope<br/>→ one-hot"]
    end
    CT --> V["20 colunas"] --> M["Classificador"]
```

| Grupo | Colunas | Tratamento | Justificativa |
|---|---|---|---|
| Zeros = faltante | `Cholesterol`, `RestingBP` | `SimpleImputer(missing_values=0, strategy="median")` + `StandardScaler` | Zero é impossível nessas medidas. A mediana é robusta à assimetria e aos outliers. |
| Numéricos | `Age`, `FastingBS`, `MaxHR`, `Oldpeak` | `SimpleImputer(strategy="median")` + `StandardScaler` | Não há faltantes hoje; o imputador protege contra entradas incompletas. Padronizar é necessário para Regressão Logística, SVM e k-NN. |
| Categóricos | `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope` | `OneHotEncoder(handle_unknown="ignore")` | Categorias sem ordem natural. `ignore` evita erro com uma categoria inesperada. |

**Decisões tomadas sobre o que *não* fazer:**

- **Não remover outliers.** Os valores extremos (pressão de 80 a 200 mmHg, colesterol até 603 mg/dl, `Oldpeak` negativo) são clinicamente plausíveis e carregam informação. Os modelos de árvore são robustos a eles, e a padronização não é distorcida a ponto de prejudicar os demais.
- **Não reamostrar (SMOTE/undersampling).** A proporção de 55/45 é um desbalanceamento leve. Em vez de criar ou descartar pacientes, `class_weight="balanced"` entra como hiperparâmetro e a busca decide se ajuda.
- **`FastingBS` padronizado, mesmo sendo binário.** Não altera o resultado de nenhum modelo; foi mantido como na versão inicial.

### 7.1 Experimento de sensibilidade: o colesterol zero

Como `Cholesterol = 0` está fortemente associado ao alvo (seção 2), duas variantes são comparadas na validação cruzada:

| Variante | Tratamento | Papel |
|---|---|---|
| **(a)** | Zero → mediana | **Modelo final** |
| (b) | Zero → mediana + coluna indicadora "colesterol ausente" | Experimento documentado |

A variante (b) tende a melhorar as métricas, mas o ganho viria de aprender **"colesterol não medido → doente"**, que provavelmente reflete como os dados foram coletados, e não um fator clínico. Um modelo assim generalizaria mal para outros hospitais e seria injusto com pacientes cujo exame simplesmente não foi registrado. Por isso (a) é o modelo final, e a diferença entre (a) e (b) é reportada como evidência do viés dos dados.

---

## 8. Modelos e busca de hiperparâmetros

O enunciado exige um baseline simples e pelo menos dois modelos de famílias diferentes. A metodologia compara seis modelos de cinco famílias:

| Papel | Modelo | Família | Por que incluir | Hiperparâmetros buscados |
|---|---|---|---|---|
| Piso | `DummyClassifier` (classe majoritária) | — | Mostra o desempenho de "não aprender nada". Qualquer modelo útil precisa superá-lo com folga. | — |
| **Baseline** | `LogisticRegression` | Linear | Modelo simples e interpretável, citado pelo enunciado como baseline | `C`, `class_weight` |
| Comparado | `RandomForestClassifier` | Ensemble (*bagging*) | Modelo da versão inicial; robusto, captura interações | `n_estimators`, `max_depth`, `min_samples_leaf`, `class_weight` |
| Comparado | `HistGradientBoostingClassifier` | Ensemble (*boosting*) | Costuma ser o estado da arte em dados tabulares | `learning_rate`, `max_depth`, `max_iter`, `l2_regularization` |
| Comparado | `SVC` (kernel RBF) | Máquina de vetores de suporte | Fronteiras não lineares por kernel | `C`, `gamma`, `class_weight` |
| Comparado | `KNeighborsClassifier` | Baseado em instâncias | Abordagem sem treino paramétrico; contraste conceitual | `n_neighbors`, `weights` |

- Todos são do **scikit-learn**, sem bibliotecas extras.
- Todos usam `random_state = 42` quando o modelo tem aleatoriedade.
- Os valores exatos das grades ficam registrados no código e no documento de resultados.
- As grades são pequenas de propósito: com 734 pacientes, grades grandes aumentam o risco de sobreajustar a própria busca.

---

## 9. Métricas, critério de seleção e limiar de decisão

### 9.1 Métricas reportadas

Todas são reportadas na validação cruzada (média ± desvio padrão) e no teste:

| Métrica | O que mede | Por que importa aqui |
|---|---|---|
| **Revocação** | Dos doentes, quantos o modelo detecta | Métrica principal: mede os falsos negativos |
| Precisão | Dos sinalizados, quantos são doentes | Controla o excesso de alarmes falsos |
| F1 | Média harmônica de precisão e revocação | Resume o equilíbrio entre as duas |
| AUC-ROC | Capacidade de ordenar doentes acima de saudáveis, em todos os limiares | Independe do limiar; usada para escolher hiperparâmetros |
| Acurácia | Acertos totais | Complementar; enganosa sozinha |
| Matriz de confusão | VN, FP, FN, VP | Mostra os erros em número de pacientes |

### 9.2 Critério de seleção

- **Busca de hiperparâmetros:** maximiza a **AUC-ROC**. Ela não depende de um limiar arbitrário e é mais estável em amostras pequenas que métricas como F1 em 0,5.
- **Escolha do modelo:** maior **AUC-ROC média** na validação cruzada aninhada.
- **Regra de parcimônia:** se um modelo mais simples ficar a menos de um desvio padrão do melhor, prefere-se o mais simples. A diferença não é distinguível do ruído, e um modelo simples é mais fácil de explicar e auditar.

### 9.3 Ajuste do limiar de decisão

Por padrão, um classificador prevê "doente" quando a probabilidade passa de 0,5. Esse valor não tem nada de especial para o problema. Como o objetivo é reduzir falsos negativos, o limiar é ajustado:

1. Obtêm-se as **probabilidades *out-of-fold*** do modelo final no conjunto de desenvolvimento: cada paciente recebe a probabilidade de um modelo que não o viu no treino.
2. Entre os limiares que garantem **revocação ≥ 0,90** nessas predições, escolhe-se o de **maior precisão**.
3. O limiar é embutido no pipeline salvo (`FixedThresholdClassifier`). Assim a aplicação aplica o mesmo critério sem reimplementar nada.

```mermaid
flowchart LR
    A["Limiar alto<br/>poucos sinalizados"] -->|"diminuir o limiar"| B["Limiar baixo<br/>muitos sinalizados"]
    A -.- A1["↑ precisão · ↓ revocação<br/>mais falsos negativos"]
    B -.- B1["↑ revocação · ↓ precisão<br/>mais falsos positivos"]
```

O teste não participa dessa escolha. As métricas no teste são reportadas tanto com o limiar ajustado quanto com 0,5, para tornar o efeito do ajuste visível.

---

## 10. Interpretação e análise de erros

Feitas com o modelo final já definido. Nenhuma decisão de modelagem é tomada a partir delas.

| Análise | Método | Pergunta respondida |
|---|---|---|
| Importância global | Importância por permutação (queda de AUC ao embaralhar cada atributo) | Quais atributos o modelo realmente usa? |
| Explicação por atributo | **SHAP** (gráfico de resumo e de barras) | Em que direção cada atributo empurra o risco? |
| Análise de erros | Perfil dos falsos negativos e falsos positivos | Que tipo de paciente o modelo erra? |
| Subgrupos | Métricas separadas por `Sex` e por `Cholesterol = 0` | O modelo funciona igualmente bem para todos? |

A análise de subgrupos alimenta a discussão de **vieses e limitações**:
- O desempenho em mulheres (menos dados).
- A dependência do artefato do colesterol.
- A generalização limitada a populações parecidas com as das bases de origem.

---

## 11. Persistência do modelo

| Arquivo | Conteúdo |
|---|---|
| `models/heart_pipeline.joblib` | Pipeline completo: pré-processamento + classificador + limiar de decisão |
| `models/metadata.json` | Versão do scikit-learn, hiperparâmetros, limiar, colunas e faixas de valores esperadas, métricas no teste e data do treino |

O `metadata.json` funciona como contrato com a aplicação: define quais entradas o modelo espera e com qual versão de biblioteca ele precisa ser carregado (um arquivo `joblib` só é garantido na mesma versão do scikit-learn que o gerou).

---

## 12. Reprodutibilidade e organização do código

- **Semente fixa** (`random_state = 42`) em divisões, folds e modelos.
- **Versões fixadas** no `requirements.txt`.
- **Execução linear:** os notebooks são numerados e rodam de cima para baixo, na ordem.
- **Código compartilhado** em `src/`: a divisão dos dados e o pré-processamento existem em um só lugar.
- **Rastreabilidade:** todo número reportado é salvo em CSV em `reports/results/`, e toda figura em `reports/figures/`.
- **Testes automatizados** em `tests/` verificam a divisão (tamanhos, estratificação, teste inalterado) e o pipeline.

```
heart_disease_prediction/
├── notebooks/
│   ├── database/heart.csv
│   ├── 00_versao_inicial.ipynb      # primeira versão da equipe (histórico)
│   ├── 01_eda.ipynb                 # análise exploratória
│   ├── 02_comparacao_modelos.ipynb  # validação cruzada aninhada
│   ├── 03_modelo_final.ipynb        # busca final, limiar, avaliação no teste, persistência
│   └── 04_interpretacao.ipynb       # SHAP, permutação, erros, subgrupos
├── src/                             # configuração, dados, pré-processamento, modelos, avaliação
├── tests/                           # testes automatizados do pipeline
├── models/                          # heart_pipeline.joblib + metadata.json
├── reports/
│   ├── figures/                     # figuras (PNG, 300 dpi)
│   └── results/                     # tabelas de resultados (CSV)
└── docs/
    ├── README.md                    # índice da documentação
    ├── metodologia.md               # este documento
    ├── eda.md                       # achados da análise exploratória
    ├── resultados.md                # comparação de modelos e avaliação final
    ├── interpretacao.md             # interpretação, erros e vieses
    └── historico/                   # anotações da primeira versão
```

| Notebook | Etapa do fluxo (seção 4) |
|---|---|
| `01_eda` | Análise exploratória → decisões de pré-processamento |
| `02_comparacao_modelos` | Comparação de modelos e experimento do colesterol |
| `03_modelo_final` | Busca final → limiar → avaliação única no teste → persistência |
| `04_interpretacao` | Interpretação e análise de erros |

---

## 13. Registro de decisões

| # | Decisão | Alternativas consideradas | Motivo da escolha |
|---|---|---|---|
| D1 | Teste fixo (20%) + validação cruzada aninhada 5×5 no desenvolvimento | Treino/validação/teste fixos (versão inicial); só `GridSearchCV` | Validação de 184 pacientes é instável; a CV aninhada dá estimativa sem otimismo e com desvio padrão |
| D2 | Revocação como métrica principal; busca por AUC-ROC; limiar para revocação ≥ 0,90 | Acurácia; F1 em 0,5; maximizar F1 | Falso negativo é o erro mais grave na triagem; AUC é estável para busca; o limiar traduz a prioridade clínica |
| D3 | Manter o pré-processamento inicial; colesterol zero → mediana, sem indicador | Indicador de ausência; remover as linhas com zero | Remover descartaria 18,7% dos dados; o indicador aprenderia um artefato de coleta |
| D4 | Seis modelos (piso, baseline linear e quatro famílias) do scikit-learn | XGBoost/LightGBM; redes neurais | Cobre famílias distintas sem dependências extras; `HistGradientBoosting` representa o *boosting* |
| D5 | Interpretação com permutação + SHAP + análise de erros e subgrupos | Só importância nativa das árvores | Métodos agnósticos ao modelo; subgrupos sustentam a discussão de vieses |
| D6 | Persistir o pipeline completo com limiar embutido + metadados | Salvar só o classificador | A aplicação não precisa reimplementar pré-processamento nem limiar |
| D7 | Não remover outliers; não reamostrar | Remoção por IQR; SMOTE | Valores clinicamente plausíveis; desbalanceamento leve |
| D8 | Manter a versão inicial como `00_versao_inicial.ipynb` | Apagar | Preserva o histórico e a contribuição da equipe |
