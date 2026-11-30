"""Métricas, validação cruzada aninhada e figuras reutilizáveis (seções 5.2 e 9).

Validação cruzada aninhada (nested CV), em duas camadas:

- Laço EXTERNO (5 folds): estima o desempenho. Em cada fold, ~587 pacientes
  são usados para treinar e ~147 ficam de fora, para medir.
- Laço INTERNO (GridSearchCV, 5 folds sobre os ~587): escolhe os
  hiperparâmetros pela AUC-ROC e retreina a melhor combinação nos ~587.

Os pacientes do fold externo nunca são vistos pela busca. Por isso a métrica
externa é uma estimativa honesta do procedimento "modelo + busca", ao
contrário da nota interna (``best_score_``), que é otimista porque foi
justamente a usada para escolher a melhor combinação.
"""

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import SEED

# Nomes das métricas nas tabelas (ordem de apresentação).
METRICAS = ["acuracia", "precisao", "revocacao", "f1", "auc"]
ROTULOS_METRICAS = {
    "acuracia": "Acurácia",
    "precisao": "Precisão",
    "revocacao": "Revocação",
    "f1": "F1",
    "auc": "AUC-ROC",
}


def criar_folds(n_splits=5):
    """StratifiedKFold usado em TODA validação cruzada do projeto.

    Estratificado (cada fold mantém ~55% de positivos), embaralhado e com
    semente fixa: os mesmos dados geram sempre os mesmos folds.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def pontuacao_positiva(modelo, X):
    """Pontuação da classe positiva, usada na AUC.

    Probabilidade da classe 1 quando o modelo tem ``predict_proba``. O SVC
    (sklearn 1.9) não tem; usa-se então ``decision_function``. A AUC só
    depende da ORDEM dos pacientes, então as duas servem.
    """
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


def calcular_metricas(y_true, y_pred, y_score):
    """Métricas de um conjunto de avaliação (ex.: um fold externo).

    ``y_pred`` é a decisão padrão do modelo (``predict``): probabilidade >= 0,5,
    ou ``decision_function`` >= 0 no caso do SVC.
    ``y_score`` é a pontuação contínua (para a AUC).
    """
    vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "acuracia": accuracy_score(y_true, y_pred),
        # zero_division=0: se o modelo não prever nenhum positivo, precisão = 0
        "precisao": precision_score(y_true, y_pred, zero_division=0),
        "revocacao": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_score),
        "vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp),
    }


def curva_limiar(y_true, y_score):
    """Precisão e revocação para cada limiar possível (seção 9.3 da metodologia).

    Usa ``precision_recall_curve``: para cada limiar t, o paciente é
    classificado como positivo quando ``y_score >= t`` (a mesma regra do
    ``FixedThresholdClassifier``).

    Retorna um DataFrame com as colunas ``limiar``, ``precisao``, ``revocacao``,
    em ordem crescente de limiar.
    """
    precisao, revocacao, limiares = precision_recall_curve(y_true, y_score)
    # precision_recall_curve devolve um ponto extra no fim (revocação 0,
    # sem limiar): ele é descartado.
    return pd.DataFrame({
        "limiar": limiares,
        "precisao": precisao[:-1],
        "revocacao": revocacao[:-1],
    })


def escolher_limiar(y_true, y_score, revocacao_minima=0.90):
    """Regra aprovada: entre os limiares com revocação >= mínima, o de maior precisão.

    Empate de precisão (raro): fica o de maior revocação, isto é, o limiar
    menor, que deixa escapar menos doentes.

    Deve receber predições out-of-fold do conjunto de desenvolvimento, nunca
    do teste.

    Retorna um dicionário com ``limiar``, ``precisao`` e ``revocacao``.
    """
    curva = curva_limiar(y_true, y_score)
    candidatos = curva[curva["revocacao"] >= revocacao_minima]
    if candidatos.empty:
        raise ValueError(f"Nenhum limiar atinge revocação >= {revocacao_minima}")
    melhor = candidatos.sort_values(["precisao", "revocacao"], ascending=False).iloc[0]
    return {k: float(melhor[k]) for k in ["limiar", "precisao", "revocacao"]}


def nested_cv(pipeline, grade, X, y, n_jobs=-1):
    """Validação cruzada aninhada 5x5 de um modelo.

    Parâmetros
    ----------
    pipeline : Pipeline não ajustado (pré-processamento + classificador).
    grade : dict com a grade do GridSearchCV (pode ser vazia).
    X, y : conjunto de desenvolvimento.

    Retorna
    -------
    pandas.DataFrame com uma linha por fold externo: métricas externas,
    matriz de confusão, AUC interna (``best_score_``) e melhores
    hiperparâmetros.
    """
    externo = criar_folds()
    linhas = []

    for fold, (idx_treino, idx_val) in enumerate(externo.split(X, y), start=1):
        X_tr, y_tr = X.iloc[idx_treino], y.iloc[idx_treino]
        X_val, y_val = X.iloc[idx_val], y.iloc[idx_val]

        # Laço interno: busca em grade só com o treino deste fold externo.
        # O pré-processamento está dentro do pipeline, então também é
        # reajustado em cada fold interno (sem vazamento).
        busca = GridSearchCV(
            pipeline, grade, scoring="roc_auc", cv=criar_folds(),
            n_jobs=n_jobs, refit=True,
        )
        busca.fit(X_tr, y_tr)

        # Avaliação no fold externo: pacientes que a busca nunca viu.
        y_pred = busca.predict(X_val)
        y_score = pontuacao_positiva(busca, X_val)

        linha = {"fold": fold, "n_treino": len(idx_treino), "n_val": len(idx_val)}
        linha.update(calcular_metricas(y_val, y_pred, y_score))
        linha["auc_interna"] = busca.best_score_
        # remove o prefixo "modelo__" para ficar legível
        linha["hiperparametros"] = {k.replace("modelo__", ""): v
                                    for k, v in busca.best_params_.items()}
        linhas.append(linha)

    return pd.DataFrame(linhas)


def resumir(folds, por="modelo", metricas=METRICAS):
    """Média e desvio padrão (amostral, ddof=1) de cada métrica entre os folds."""
    agg = folds.groupby(por, sort=False)[metricas].agg(["mean", "std"])
    agg.columns = [f"{m}_{estat.replace('mean', 'media').replace('std', 'dp')}"
                   for m, estat in agg.columns]
    return agg.reset_index()


def formatar_media_dp(media, dp, casas=3):
    """0.91234, 0.0213 -> '0,912 ± 0,021' (vírgula decimal, como no artigo)."""
    return f"{media:.{casas}f} ± {dp:.{casas}f}".replace(".", ",")


def boxplot_por_modelo(ax, folds, metrica, ordem, cor="#9c9c9c", cor_pontos="#3b3b3b"):
    """Boxplot de uma métrica por modelo, com os 5 folds desenhados por cima.

    Com só 5 valores por modelo, o boxplot sozinho esconde demais: os pontos
    mostram cada fold. A média aparece como um losango branco.
    """
    dados = [folds.loc[folds["modelo"] == m, metrica].to_numpy() for m in ordem]
    posicoes = np.arange(len(ordem))

    ax.boxplot(
        # whis=(0, 100): bigodes do mínimo ao máximo. Com 5 pontos, o critério
        # de 1,5 x IQR marcaria um fold como "outlier" sem sentido.
        dados, positions=posicoes, widths=0.5, vert=False, patch_artist=True,
        whis=(0, 100), showfliers=False,
        boxprops=dict(facecolor=cor, alpha=0.35, edgecolor=cor),
        medianprops=dict(color=cor_pontos, linewidth=1.5),
        whiskerprops=dict(color=cor), capprops=dict(color=cor),
    )
    # pontos de cada fold, com um pequeno deslocamento vertical fixo
    deslocamento = np.linspace(-0.12, 0.12, 5)
    for pos, valores in zip(posicoes, dados):
        ax.scatter(valores, pos + deslocamento[:len(valores)], s=18,
                   color=cor_pontos, zorder=3, linewidths=0)
        ax.scatter(valores.mean(), pos, marker="D", s=40, color="white",
                   edgecolors=cor_pontos, zorder=4, linewidths=1.2)

    ax.set_yticks(posicoes, ordem)
    # primeiro modelo da lista em cima (com sharey, o eixo pode já estar invertido)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    # vírgula decimal nos rótulos do eixo, como no artigo
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_xlabel(ROTULOS_METRICAS.get(metrica, metrica))
    ax.grid(axis="y", visible=False)
    return ax
