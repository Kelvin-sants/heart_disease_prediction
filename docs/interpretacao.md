# Interpretação do modelo e análise de erros

Este documento descreve o que o modelo final aprendeu, onde ele erra, para quem funciona pior e quais limitações isso impõe ao uso. O protocolo está em [metodologia.md](metodologia.md) (seção 10); o modelo e suas métricas, em [resultados.md](resultados.md) (seção 2).

- **Notebook:** [`notebooks/04_interpretacao.ipynb`](../notebooks/04_interpretacao.ipynb).
- **Tabelas:** `reports/results/interp_*.csv` (todos os números deste documento vêm delas).
- **Figuras:** `reports/figures/interp_*.png`.

> O modelo é um apoio à triagem de risco e **não substitui avaliação médica**.

---

## Sumário

1. [Escopo e cuidados](#1-escopo-e-cuidados)
2. [O que o modelo aprendeu: coeficientes](#2-o-que-o-modelo-aprendeu-coeficientes)
3. [Importância por permutação](#3-importância-por-permutação)
4. [SHAP](#4-shap)
5. [Análise de erros](#5-análise-de-erros)
6. [Subgrupos: sexo e colesterol zero](#6-subgrupos-sexo-e-colesterol-zero)
7. [O artefato do colesterol zero e o papel de `FastingBS`](#7-o-artefato-do-colesterol-zero-e-o-papel-de-fastingbs)
8. [Vieses e limitações de generalização](#8-vieses-e-limitações-de-generalização)
9. [Trabalhos futuros](#9-trabalhos-futuros)

---

## 1. Escopo e cuidados

- **Modelo analisado:** exatamente o modelo salvo (`models/heart_pipeline.joblib`): Regressão Logística (`C = 1`, `class_weight = None`) com limiar de decisão 0,417. Nada nesta etapa alterou o modelo ou qualquer decisão de modelagem.
- **Uso do teste:** o teste foi avaliado uma única vez no notebook 03. Aqui as predições do teste são **lidas** do arquivo salvo (`teste_predicoes.csv`). O teste volta a ser usado só para **descrever** o modelo (permutação e SHAP), nunca para escolher algo.
- **Dois conjuntos de análise:**

  | Conjunto | Pacientes | FN | FP | Uso |
  |---|---|---|---|---|
  | Predições *out-of-fold* (OOF) do desenvolvimento | 734 | 39 | 69 | Principal para erros e subgrupos: 4 vezes mais pacientes |
  | Teste | 184 | 6 | 16 | Confirmação em pacientes realmente novos |

  Nas predições OOF, cada paciente foi previsto por um modelo que não o viu no treino (notebook 03).
- **Modelos auxiliares.** Duas análises (a permutação com validação cruzada e o teste do `FastingBS`, seção 7.3) ajustam Regressões Logísticas com os mesmos hiperparâmetros, **só no desenvolvimento**, como instrumento de medição. Eles não substituem o modelo final.

---

## 2. O que o modelo aprendeu: coeficientes

A Regressão Logística é um **classificador**: soma os atributos com pesos e passa a soma (o **log-odds**) por uma sigmoide para obter a probabilidade. Cada coeficiente $b$ indica quanto o log-odds muda, e $e^{b}$ é a **razão de chances**, o fator que multiplica a chance de doença.

- Numéricos estão padronizados: o coeficiente vale por **1 desvio padrão**. O efeito por unidade original está em `interp_coeficientes.csv`.
- Categóricos estão em one-hot completo (sem categoria de referência). Com a regularização, o que tem interpretação é a **diferença entre categorias do mesmo atributo**.
- Coeficientes medem **associação ajustada** pelos demais atributos, não causa.

![Coeficientes da Regressão Logística](../reports/figures/interp_coeficientes.png)

| Efeito | Razão de chances | Fonte |
|---|---|---|
| `ST_Slope = Flat` contra `Up` | **10,4** | `interp_contrastes_categoricos.csv` |
| `ST_Slope = Down` contra `Up` | 4,3 | idem |
| `ChestPainType = ASY` contra `ATA` / `NAP` / `TA` | 5,5 / 5,6 / 4,0 | idem |
| `Sex = M` contra `F` | 3,86 | idem |
| `FastingBS` de 0 para 1 | 3,57 | `interp_coeficientes.csv` |
| `ExerciseAngina = Y` contra `N` | 2,31 | `interp_contrastes_categoricos.csv` |
| `Oldpeak`, por mm | 1,26 | `interp_coeficientes.csv` |
| `MaxHR`, por desvio padrão (≈ 26 bpm) | 0,75 | idem |
| `Age`, por desvio padrão (≈ 9 anos) | 1,07 | idem |
| `Cholesterol`, por desvio padrão | 1,05 | idem |
| `RestingBP`, por desvio padrão | 0,98 | idem |
| `RestingECG = LVH` contra `Normal` | 1,24 | `interp_contrastes_categoricos.csv` |

**Leitura.**

- **A decisão é dominada pelos sinais do teste de esforço e pelos sintomas.** As direções batem com a EDA ([eda.md](eda.md): 83% de positivos com `ST_Slope = Flat` contra 18% com `Up`; 79% com `ASY` contra 14% com `ATA`) e com a clínica, porque inclinação do ST plana/descendente, angina no esforço, depressão do ST e baixa frequência máxima são sinais de isquemia.
- **Colesterol, pressão, idade e ECG de repouso quase não pesam.** A idade tem correlação de 0,24 com o alvo na EDA, mas seu efeito já é capturado por atributos correlacionados (`MaxHR`, `ST_Slope`).
- **Dois pesos pedem cautela:**
  - `FastingBS` (3,57) é inflado pelo artefato do colesterol (seção 7);
  - `Sex` (3,86) reflete em parte a composição da amostra (mulheres do desenvolvimento: 28% de positivos, contra 63% dos homens), com consequências na seção 6.

---

## 3. Importância por permutação

Embaralha-se um dos 11 atributos originais entre os pacientes e mede-se **quanto a AUC cai** (`scoring="roc_auc"`, 30 repetições, `random_state=42`). A permutação é aplicada ao pipeline completo, então cada atributo categórico é avaliado inteiro.

- **Teste:** modelo final, 184 pacientes; o desvio é entre as 30 repetições.
- **Complemento:** validação cruzada no desenvolvimento, com os mesmos 5 folds do projeto; o desvio é entre os folds.

![Importância por permutação no teste e na validação cruzada](../reports/figures/interp_permutacao.png)

| Atributo | Queda de AUC no teste | Queda de AUC na CV (desenvolvimento) |
|---|---|---|
| `ST_Slope` | **0,078** | **0,103** |
| `ChestPainType` | 0,032 | 0,045 |
| `Sex` | 0,024 | 0,017 |
| `FastingBS` | 0,020 | 0,015 |
| `Oldpeak` | 0,011 | 0,004 |
| `ExerciseAngina` | 0,009 | 0,011 |
| `MaxHR` | −0,001 | 0,006 |
| `Cholesterol`, `Age`, `RestingECG`, `RestingBP` | ≤ 0,002 | ≤ 0 |

AUC no teste sem permutar: 0,933. Valores em `interp_permutacao_teste.csv` e `interp_permutacao_cv.csv`.

**Leitura.**

- **Quatro atributos sustentam o desempenho** (`ST_Slope`, `ChestPainType`, `Sex`, `FastingBS`), na mesma ordem nos dois conjuntos.
- **Atributos correlacionados se "cobrem".** `MaxHR` tem a maior correlação com o alvo entre os numéricos (−0,41), mas embaralhá-lo quase não afeta a AUC no teste: `ExerciseAngina`, `ST_Slope` e `Oldpeak` carregam informação parecida. Essa é uma limitação conhecida da permutação, que subestima atributos redundantes.
- **O colesterol medido praticamente não é usado pelo modelo.**

---

## 4. SHAP

O SHAP decompõe a predição de **cada paciente** em contribuições de cada atributo: log-odds do paciente = valor base + soma dos SHAP. No modelo linear, com atributos tratados como independentes (`shap.LinearExplainer`, referência = os 734 do desenvolvimento), o cálculo é exato: $\text{SHAP}_j = b_j\,(x_j - \bar{x}_j)$. O notebook confere essa igualdade numericamente.

**Permutação × SHAP: as duas respondem a perguntas diferentes.**

| | Permutação | SHAP |
|---|---|---|
| Pergunta | Quanto o **desempenho** piora sem o atributo? | Quanto o atributo **mudou a predição** de cada paciente? |
| Escala | Queda de AUC (global) | Log-odds (por paciente) |
| Mostra a direção do efeito | Não | Sim |
| Usa o rótulo verdadeiro | Sim | Não |

![SHAP beeswarm no teste](../reports/figures/interp_shap_beeswarm.png)

Cada ponto é um paciente do teste. A posição horizontal é a contribuição para o log-odds de doença; a cor é o valor do atributo (amarelo = alto ou "sim"; roxo = baixo ou "não").

- `ST_Slope = Up` empurra para **saudável** (~−0,75); `ChestPainType = ASY`, `ST_Slope = Flat` e `FastingBS = 1` empurram para **doente**.
- `MaxHR` alto empurra para saudável e `Oldpeak` alto para doente; entre os numéricos, são os de maior espalhamento.

![Importância global pelo SHAP](../reports/figures/interp_shap_barras.png)

| Posição | Atributo | Média de \|SHAP\| (teste) | Posição na permutação (teste / CV) |
|---|---|---|---|
| 1 | `ST_Slope` | 1,08 | 1 / 1 |
| 2 | `ChestPainType` | 0,85 | 2 / 2 |
| 3 | `FastingBS` | 0,46 | 4 / 4 |
| 4 | `Sex` | 0,45 | 3 / 3 |
| 5 | `ExerciseAngina` | 0,40 | 6 / 5 |
| 6 | `MaxHR` | 0,23 | 10 / 6 |
| 7 | `Oldpeak` | 0,21 | 5 / 7 |
| 8–11 | `RestingECG`, `Age`, `Cholesterol`, `RestingBP` | ≤ 0,07 | — |

O SHAP dos categóricos é a soma das colunas do one-hot, o que é válido porque o modelo é aditivo. Tabelas: `interp_shap_importancia_atributos.csv`, `interp_shap_importancia_colunas.csv` e `interp_ranking_shap_permutacao.csv`.

**Leitura.**

- Os dois métodos concordam nos quatro primeiros. Divergem em `MaxHR`: o modelo o **usa** na conta (SHAP), mas sua informação é **redundante** (permutação).
- `FastingBS` com a mesma importância de `Sex` destoa do esperado clinicamente (seção 7).

---

## 5. Análise de erros

Perfis dos quatro grupos no limiar 0,417: VP, FN (doente não detectado, o erro grave), VN e FP (exames a mais).

![Perfil dos erros nas predições OOF](../reports/figures/interp_erros_perfil_oof.png)

| Característica (OOF) | VP (367) | **FN (39)** | VN (259) | **FP (69)** |
|---|---|---|---|---|
| Probabilidade mediana | 0,928 | 0,275 | 0,072 | 0,759 |
| `ST_Slope = Up` | 8% | **72%** | 93% | 23% |
| `ExerciseAngina = Y` | 68% | **10%** | 6% | 45% |
| `ChestPainType = ASY` | 82% | 41% | 17% | **61%** |
| `ST_Slope = Flat` | 82% | 26% | 6% | **70%** |
| `Oldpeak = 0` | 23% | 54% | 72% | 19% |
| `MaxHR` médio | 124 | 150 | 151 | 136 |
| `Sex = M` | 91% | 72% | 62% | 81% |
| `FastingBS = 1` | 34% | 21% | 8% | 22% |
| `Cholesterol = 0` | 29% | 21% | 3% | 9% |

Perfil completo, inclusive o do teste: `interp_erros_perfil_oof.csv` e `interp_erros_perfil_teste.csv`.

**Falsos negativos: doentes com apresentação de "saudável".** O perfil dos FN é quase o dos VN: inclinação do ST ascendente, sem angina no esforço, frequência máxima alta. Com os 11 atributos, esses pacientes não se distinguem dos saudáveis.

- **Os 6 FN do teste** (`interp_erros_fn_teste.csv`) seguem o padrão de forma ainda mais extrema: nenhum é `ASY` e nenhum tem angina no esforço; 5 têm `ST_Slope = Up`.
  - Receberam probabilidade de 0,05 a 0,16, ou seja, foram perdidos **com convicção**, e não por pouco.
  - Dois têm `Oldpeak` alto (3,0 e 3,2), mas o peso de `ST_Slope = Up` prevaleceu.
- Na OOF, 18 dos 39 FN tinham probabilidade ≥ 0,30 (perto do limiar) e 10 ficaram abaixo de 0,15 (`interp_erros_distancia_limiar.csv`).
- **Mulheres são 28% dos FN** (11 de 39), mas só 11% dos doentes (44 de 406). Ver a seção 6.

**Falsos positivos: saudáveis com apresentação de "doente".** O perfil é o de doentes típicos: mais homens, dor assintomática, ST plano e angina no esforço. Em 26 dos 69, o modelo deu probabilidade ≥ 0,80. Colesterol zero (9% contra 3% dos VN) e `FastingBS = 1` (22% contra 8%) também são mais frequentes. Isso é coerente com o modelo empurrar para "doente" quem se parece com o grupo do colesterol zero.

**Conclusão.** Os erros não são aleatórios: o modelo erra os **casos atípicos**. Resolver esses casos exigiria informação que o conjunto não tem (por exemplo, exames de imagem ou angiografia).

---

## 6. Subgrupos: sexo e colesterol zero

Métricas no limiar 0,417, com IC 95% por bootstrap (2000 reamostragens dentro do grupo, `seed 42`). A revocação e a especificidade olham uma classe de cada vez, então podem ser comparadas entre grupos com prevalências diferentes. Tabela completa: `interp_subgrupos.csv`.

![Revocação e especificidade por subgrupo](../reports/figures/interp_subgrupos.png)

### 6.1 Sexo

| Grupo | Conjunto | Doentes / pacientes | Revocação (IC 95%) | Especificidade (IC 95%) | AUC | Prob. média / taxa real |
|---|---|---|---|---|---|---|
| Homens | OOF | 362 / 579 | **0,923** (0,895–0,949) | 0,742 (0,683–0,800) | 0,912 | 0,623 / 0,625 |
| Mulheres | OOF | 44 / 155 | **0,750** (0,613–0,868) | 0,883 (0,816–0,943) | 0,898 | 0,292 / 0,284 |
| Homens | teste | 96 / 146 | 0,948 (0,898–0,989) | 0,740 (0,612–0,860) | 0,919 | 0,619 / 0,658 |
| Mulheres | teste | 6 / 38 | 0,833 (0,500–1,000) | 0,906 (0,794–1,000) | 0,938 | 0,203 / 0,158 |

- **O modelo detecta menos doenças em mulheres.** Na OOF, a revocação feminina (0,750) fica abaixo da meta de 0,90, e os intervalos de homens e mulheres não se sobrepõem: 11 das 44 mulheres doentes não seriam encaminhadas.
- **A causa é o limiar único, não a ordenação.** A AUC é parecida entre os sexos e a calibração média é boa nos dois. Mas o coeficiente de `Sex` baixa a probabilidade de todas as mulheres, e as doentes ficam abaixo de 0,417 com mais frequência. Em troca, a especificidade feminina é maior. A meta de revocação foi ajustada na população inteira, que tem 79% de homens.
- **No teste há só 6 mulheres doentes** (revocação = 5 de 6, IC de 0,50 a 1,00): esse número não permite conclusões. A evidência vem da OOF.
- Um limiar por sexo poderia equilibrar a revocação, mas seria uma nova decisão de modelagem, com implicações éticas por tratar grupos de forma diferente. Não foi feito.

### 6.2 Colesterol zero

| Grupo | Conjunto | Doentes / pacientes | Taxa real | Prob. média | Revocação (IC 95%) | Especificidade (IC 95%) | AUC |
|---|---|---|---|---|---|---|---|
| `Cholesterol > 0` | OOF | 290 / 605 | 0,479 | 0,504 | 0,893 (0,858–0,928) | 0,800 (0,754–0,844) | 0,916 |
| `Cholesterol = 0` | OOF | 116 / 129 | 0,899 | **0,785** | 0,931 (0,883–0,974) | 0,538 (0,250–0,812) | 0,890 |
| `Cholesterol > 0` | teste | 66 / 141 | 0,468 | 0,479 | 0,924 (0,855–0,984) | 0,827 (0,731–0,905) | 0,940 |
| `Cholesterol = 0` | teste | 36 / 43 | 0,837 | **0,711** | 0,972 (0,912–1,000) | 0,571 (0,167–1,000) | 0,794 |

- **O modelo acerta o grupo do zero, mas subestima o risco dele:** prevê 0,785 em média contra 0,899 real (OOF). É o comportamento esperado da variante sem indicador ([metodologia, 7.1](metodologia.md#71-experimento-de-sensibilidade-o-colesterol-zero)): o modelo não aprende o atalho "zero → doente" e chega à probabilidade alta só pelos outros atributos do paciente.
- No grupo com colesterol medido, a probabilidade média fica um pouco acima da taxa real (0,504 contra 0,479). O risco do grupo do zero "vaza" para pacientes parecidos com ele (seção 7).
- A especificidade no grupo do zero se baseia em **13 saudáveis** na OOF e 7 no teste, com intervalos amplos demais para qualquer conclusão.
- No grupo com colesterol medido, a revocação OOF é 0,893, levemente abaixo da meta.

---

## 7. O artefato do colesterol zero e o papel de `FastingBS`

**Hipótese** ([metodologia, seção 2](metodologia.md#2-dados)): `Cholesterol = 0` é um registro ausente concentrado em alguma base de origem com população majoritariamente doente (89,9% de positivos no desenvolvimento, contra 47,9%). O CSV não identifica a base, então a hipótese não pode ser confirmada diretamente. Esta seção verifica **por onde o artefato chega ao modelo**. Todas as análises usam só o desenvolvimento.

### 7.1 O valor imputado é neutro

| Item | Valor |
|---|---|
| Mediana imputada no lugar do zero | 238 mg/dl |
| Média e desvio padrão usados na padronização (após a imputação) | 245,1 e 54,2 mg/dl |
| 238 na escala padronizada | −0,13 |
| Contribuição SHAP do colesterol imputado | **−0,006 log-odds** |
| Faixa de contribuições dos valores reais medidos | −0,14 a +0,31 |
| Pacientes do desenvolvimento em 238 (129 zeros + 3 reais) | 132 |

Fonte: `interp_colesterol_imputado.csv`.

- Ter colesterol zero **não altera a predição pelo próprio colesterol**.
- **A hipótese do "pico" levantada na comparação de modelos** ([resultados, 1.7](resultados.md#17-experimento-do-colesterol-zero)) não se aplica à Regressão Logística. Um modelo de árvore poderia isolar o valor exato 238; um modelo linear tem uma única inclinação para o colesterol e não trata um ponto específico de forma especial.

### 7.2 Por que o grupo do zero recebe probabilidade alta

![SHAP médio por grupo de colesterol](../reports/figures/interp_colesterol_zero_shap_medio.png)

Em média, o grupo com colesterol zero fica **1,89 log-odds** acima do grupo com colesterol medido. A diferença se divide assim (`interp_colesterol_zero_shap_medio.csv`):

| Atributo | Diferença de SHAP médio (zero − medido) |
|---|---|
| `ST_Slope` | +0,54 |
| **`FastingBS`** | **+0,50** |
| `ChestPainType` | +0,36 |
| `MaxHR` | +0,23 |
| `Sex` | +0,23 |
| `Cholesterol` | −0,01 |

Parte da diferença é clínica: o grupo tem mais sinais de isquemia. Mas **`FastingBS` responde sozinho por ~26%** dela (0,50 de 1,89).

### 7.3 `FastingBS` como proxy do artefato

**Taxas brutas no desenvolvimento** (`interp_fastingbs_taxas.csv`):

| Grupo | `FastingBS` | Pacientes | Taxa de doentes |
|---|---|---|---|
| `Cholesterol = 0` | 0 | 58 | 79,3% |
| `Cholesterol = 0` | 1 | 71 | **98,6%** |
| `Cholesterol > 0` | 0 | 508 | 44,7% |
| `Cholesterol > 0` | 1 | 97 | 64,9% |

`FastingBS = 1` aparece em 55% do grupo do zero, contra 16% dos demais.

**Teste com modelos auxiliares.** A mesma Regressão Logística (`C = 1`) foi ajustada de três formas, e mediu-se o efeito de `FastingBS` de 0 para 1. A incerteza vem de um bootstrap de 1000 reamostragens dos 734, com os três modelos reajustados em cada uma, o que permite comparações pareadas.

![Razão de chances de FastingBS por ajuste](../reports/figures/interp_fastingbs_proxy.png)

| Ajuste | Pacientes | Razão de chances (IC 95%) |
|---|---|---|
| Final (variante a) | 734 | **3,57** (2,11–6,96) |
| Com indicador de colesterol ausente (variante b) | 734 | 2,25 (1,21–4,48) |
| Sem os pacientes com colesterol zero | 605 | **1,31** (0,67–2,80) |

| Comparação | Queda do efeito (log-odds) | IC 95% pareado |
|---|---|---|
| Final − com indicador | 0,46 | 0,21–0,79 |
| Final − sem os zeros | 1,01 | 0,59–1,46 |

Fontes: `interp_fastingbs_proxy.csv` e `interp_fastingbs_proxy_diferencas.csv`.

**Conclusões.**

1. **O pré-processamento fechou as duas portas diretas do artefato.** O valor imputado é neutro, e não há coluna indicadora.
2. **O artefato entra por uma porta lateral: `FastingBS`.** Como `FastingBS = 1` é muito mais frequente no grupo do zero, o modelo usa esse atributo para se aproximar da alta taxa de doença do grupo.
   - Com uma coluna indicadora disponível, o peso de `FastingBS` cai.
   - Sem o grupo do zero, cai para uma razão de chances não distinguível de 1.
3. **Consequência.** O peso de `FastingBS` no modelo final é inflado. Na aplicação, pacientes com glicemia de jejum alta tendem a receber risco maior do que o efeito clínico justificaria nesses dados, e o modelo deve generalizar mal para populações sem esse padrão de coleta.
4. **Limites da verificação:**
   - ela mostra associação no modelo, não a causa do artefato;
   - o ajuste sem os zeros também muda a população;
   - os intervalos são largos (168 pacientes com `FastingBS = 1` no desenvolvimento).

---

## 8. Vieses e limitações de generalização

| Limitação | Evidência | Impacto |
|---|---|---|
| **Desempenho pior em mulheres** | Revocação OOF 0,750 (IC 0,61–0,87) contra 0,923 nos homens; mulheres são 28% dos FN e 11% dos doentes | Mais doenças não detectadas em mulheres. A meta de revocação vale para a população como um todo, não para cada grupo |
| **Peso de `FastingBS` inflado pelo artefato de coleta** | Razão de chances 3,57 → 1,31 sem o grupo do colesterol zero | Risco superestimado em pacientes com glicemia alta; generalização ruim fora destas bases |
| **Erros em casos atípicos** | FN com perfil de saudável (72% `ST_Slope = Up`), perdidos com probabilidade baixa | Não se corrige com limiar; depende de informação ausente nos dados |
| **Origem dos dados desconhecida** | 5 bases da UCI combinadas, sem coluna de origem | Não é possível verificar o artefato diretamente nem estimar o desempenho por hospital |
| **Subgrupos pequenos** | 44 mulheres doentes no desenvolvimento e 6 no teste; 13 e 7 saudáveis com colesterol zero | Métricas por subgrupo com intervalos largos |
| **Associação, não causa** | Coeficientes e SHAP descrevem o modelo, não a fisiologia | As explicações não devem ser lidas como fatores causais |

Os trabalhos futuros que respondem a essas limitações estão na [seção 9](#9-trabalhos-futuros).

---

## 9. Trabalhos futuros

Nada desta seção foi feito. Cada item seria uma nova decisão de modelagem e precisaria de um protocolo próprio, sem reutilizar o conjunto de teste deste trabalho.

### 9.1 Usar a base de origem dos dados

A principal limitação deste trabalho é não saber de qual hospital veio cada paciente (seção 8). O *Heart Disease Dataset* original da UCI, uma das fontes do conjunto usado aqui, separa os pacientes por instituição: Cleveland, Hungarian, Switzerland e VA Long Beach. Com essa informação seria possível:

| Trabalho | O que responderia | Limitação que resolve |
|---|---|---|
| **Confirmar a hipótese do artefato do colesterol**: verificar se os zeros vêm de um único hospital ou de poucos, e qual a prevalência de doença em cada um | Se a associação "colesterol ausente → doente" é de fato um efeito de coleta | Origem desconhecida; artefato do colesterol (seção 7) |
| **Validação externa por hospital** (*leave-one-hospital-out*): treinar com três bases e testar na quarta, para cada uma delas; ou usar `GroupKFold` por hospital na validação cruzada | Se o modelo generaliza para uma instituição que não viu no treino. É um cenário mais realista que a divisão aleatória usada aqui | Generalização fora destas bases |
| **Reavaliar `FastingBS` e o colesterol controlando pela origem**, por exemplo incluindo o hospital como variável de controle ou comparando o modelo dentro de cada base | Quanto do peso de `FastingBS` (razão de chances 3,57 → 1,31) vem da mistura de populações | Peso de `FastingBS` inflado (seção 7.3) |
| **Usar atributos adicionais da base original**, como `ca` (número de vasos principais) e `thal`, disponíveis sobretudo em Cleveland | Se há ganho de desempenho com exames que este conjunto não inclui e qual o custo de faltantes nas outras bases | Erros em casos atípicos (seção 5), que dependem de informação ausente |
| **Prever a gravidade da doença**: a base original traz o alvo em níveis de 0 a 4, em vez de presença/ausência | Se o modelo distingue casos leves de graves, o que é mais útil para priorizar o atendimento | Formulação binária do problema |

### 9.2 Outras direções

| Trabalho | Motivação |
|---|---|
| **Avaliar a calibração das probabilidades** (curva de confiabilidade, Brier score) e recalibrar se necessário | A aplicação mostra a probabilidade ao usuário. Aqui só a calibração média por sexo foi conferida (seção 6), não a curva completa |
| **Reduzir a diferença de desempenho entre os sexos**: limiar por grupo, reponderação das amostras ou mais dados de mulheres, com discussão ética do *trade-off* | Revocação OOF de 0,750 nas mulheres contra 0,923 nos homens (seção 6) |
| **Remover `FastingBS` ou modelar a ausência do colesterol explicitamente** e medir o custo em desempenho | Separar o que é sinal clínico do que é efeito do artefato (seção 7) |
| **Medir a utilidade clínica**: análise de curva de decisão (*net benefit*) ou custos explícitos para falso negativo e falso positivo | A meta fixa de revocação ≥ 0,90 é uma simplificação do custo real de cada erro |
| **Validação em outra população**, mais recente e de outro país | As bases de origem são antigas e de poucas instituições; o desempenho em outra população é desconhecido |

Os itens da seção 9.1 são os mais relevantes, porque respondem diretamente às limitações identificadas neste trabalho: a origem desconhecida dos dados e o artefato do colesterol zero.
