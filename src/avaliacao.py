"""Funções de métricas, validação cruzada aninhada e escolha de limiar."""

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import SEED

METRICAS = ["acuracia", "precisao", "revocacao", "f1", "auc"]
ROTULOS_METRICAS = {
    "acuracia": "Acurácia",
    "precisao": "Precisão",
    "revocacao": "Revocação",
    "f1": "F1",
    "auc": "AUC-ROC",
}


def criar_folds(n_splits=5):
    """Cria StratifiedKFold embaralhado com semente fixa."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def pontuacao_positiva(modelo, X):
    """Retorna probabilidade da classe 1 ou decision_function (para SVC)."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


def calcular_metricas(y_true, y_pred, y_score):
    """Calcula métricas de classificação e os valores da matriz de confusão."""
    vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "acuracia": accuracy_score(y_true, y_pred),
        "precisao": precision_score(y_true, y_pred, zero_division=0),
        "revocacao": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_score),
        "vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp),
    }


def curva_limiar(y_true, y_score):
    """Calcula precisão e revocação para cada limiar da curva PR."""
    precisao, revocacao, limiares = precision_recall_curve(y_true, y_score)
    return pd.DataFrame({
        "limiar": limiares,
        "precisao": precisao[:-1],
        "revocacao": revocacao[:-1],
    })


def escolher_limiar(y_true, y_score, revocacao_minima=0.90):
    """Escolhe o limiar de maior precisão entre os que atingem a revocação mínima."""
    curva = curva_limiar(y_true, y_score)
    candidatos = curva[curva["revocacao"] >= revocacao_minima]
    if candidatos.empty:
        raise ValueError(f"Nenhum limiar atinge revocação >= {revocacao_minima}")
    melhor = candidatos.sort_values(["precisao", "revocacao"], ascending=False).iloc[0]
    return {k: float(melhor[k]) for k in ["limiar", "precisao", "revocacao"]}


def nested_cv(pipeline, grade, X, y, n_jobs=-1):
    """Executa validação cruzada aninhada 5x5 usando AUC-ROC no laço interno."""
    externo = criar_folds()
    linhas = []

    for fold, (idx_treino, idx_val) in enumerate(externo.split(X, y), start=1):
        X_tr, y_tr = X.iloc[idx_treino], y.iloc[idx_treino]
        X_val, y_val = X.iloc[idx_val], y.iloc[idx_val]

        busca = GridSearchCV(
            pipeline, grade, scoring="roc_auc", cv=criar_folds(),
            n_jobs=n_jobs, refit=True,
        )
        busca.fit(X_tr, y_tr)

        y_pred = busca.predict(X_val)
        y_score = pontuacao_positiva(busca, X_val)

        linha = {"fold": fold, "n_treino": len(idx_treino), "n_val": len(idx_val)}
        linha.update(calcular_metricas(y_val, y_pred, y_score))
        linha["auc_interna"] = busca.best_score_
        linha["hiperparametros"] = {k.replace("modelo__", ""): v
                                    for k, v in busca.best_params_.items()}
        linhas.append(linha)

    return pd.DataFrame(linhas)


def resumir(folds, por="modelo", metricas=METRICAS):
    """Calcula média e desvio padrão das métricas entre os folds."""
    agg = folds.groupby(por, sort=False)[metricas].agg(["mean", "std"])
    agg.columns = [f"{m}_{estat.replace('mean', 'media').replace('std', 'dp')}"
                   for m, estat in agg.columns]
    return agg.reset_index()


def formatar_media_dp(media, dp, casas=3):
    """Formata média e desvio padrão com vírgula decimal."""
    return f"{media:.{casas}f} ± {dp:.{casas}f}".replace(".", ",")


def boxplot_por_modelo(ax, folds, metrica, ordem, cor="#9c9c9c", cor_pontos="#3b3b3b"):
    """Desenha boxplot horizontal de uma métrica por modelo com os pontos de cada fold."""
    dados = [folds.loc[folds["modelo"] == m, metrica].to_numpy() for m in ordem]
    posicoes = np.arange(len(ordem))

    ax.boxplot(
        dados, positions=posicoes, widths=0.5, vert=False, patch_artist=True,
        whis=(0, 100), showfliers=False,
        boxprops=dict(facecolor=cor, alpha=0.35, edgecolor=cor),
        medianprops=dict(color=cor_pontos, linewidth=1.5),
        whiskerprops=dict(color=cor), capprops=dict(color=cor),
    )
    deslocamento = np.linspace(-0.12, 0.12, 5)
    for pos, valores in zip(posicoes, dados):
        ax.scatter(valores, pos + deslocamento[:len(valores)], s=18,
                   color=cor_pontos, zorder=3, linewidths=0)
        ax.scatter(valores.mean(), pos, marker="D", s=40, color="white",
                   edgecolors=cor_pontos, zorder=4, linewidths=1.2)

    ax.set_yticks(posicoes, ordem)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_xlabel(ROTULOS_METRICAS.get(metrica, metrica))
    ax.grid(axis="y", visible=False)
    return ax
