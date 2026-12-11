"""Metricas auditaveis para classificacao e desempenho.

Regras:
- Classe ausente: manter todas as classes declaradas na matriz.
- Denominador zero: retornar zero para precisao, recall e F1.
- ROC/AUC com apenas uma classe real: retornar None.
- Lote vazio: rejeitar com ValueError.
- Latencia: milissegundos por chamada, apos aquecimento.
"""

import time

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def metricas_classificacao(y_real, y_pred, classes=(0, 1)):
    """Calcula metricas gerais e individuais por classe."""

    y_real = np.asarray(y_real).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    classes = list(classes)

    if len(y_real) == 0:
        raise ValueError("Lote vazio.")

    if len(y_real) != len(y_pred):
        raise ValueError("Quantidade de rotulos incompatível.")

    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Classes invalidas.")

    if not np.isin(y_real, classes).all():
        raise ValueError("Rotulo real invalido.")

    if not np.isin(y_pred, classes).all():
        raise ValueError("Rotulo previsto invalido.")

    precisao, recall, f1, suporte = (
        precision_recall_fscore_support(
            y_real,
            y_pred,
            labels=classes,
            zero_division=0,
        )
    )

    por_classe = {}

    for i, classe in enumerate(classes):
        por_classe[str(classe)] = {
            "precisao": float(precisao[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "suporte": int(suporte[i]),
        }

    return {
        "n_amostras": len(y_real),
        "classes": classes,
        "acuracia": float(
            accuracy_score(y_real, y_pred)
        ),
        "precisao_macro": float(np.mean(precisao)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "por_classe": por_classe,
        "matriz_confusao": confusion_matrix(
            y_real,
            y_pred,
            labels=classes,
        ).tolist(),
    }


def metricas_binarias(y_real, probabilidades, limiar=0.5):
    """Avalia classificacao binaria com classe positiva 1."""

    y_real = np.asarray(y_real).reshape(-1)
    p = np.asarray(
        probabilidades,
        dtype=float
    ).reshape(-1)

    if len(y_real) == 0 or len(y_real) != len(p):
        raise ValueError("Lote vazio ou tamanhos incompatíveis.")

    if not np.isin(y_real, [0, 1]).all():
        raise ValueError("Rotulos devem ser 0 ou 1.")

    if not np.isfinite(p).all():
        raise ValueError("Probabilidades nao finitas.")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilidades fora de [0, 1].")

    if not 0 <= limiar <= 1:
        raise ValueError("Limiar invalido.")

    y_pred = (p >= limiar).astype(int)

    resultado = metricas_classificacao(
        y_real,
        y_pred,
        classes=(0, 1),
    )

    resultado["limiar"] = float(limiar)
    resultado["classe_positiva"] = 1
    resultado["auc"] = None
    resultado["roc"] = None
    resultado["curva_precisao_recall"] = None

    if len(np.unique(y_real)) == 2:

        fpr, tpr, limites_roc = roc_curve(
            y_real, p
        )

        precisao, recall, limites_pr = (
            precision_recall_curve(y_real, p)
        )

        resultado["auc"] = float(
            roc_auc_score(y_real, p)
        )

        resultado["roc"] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "limiares": [
                float(x) if np.isfinite(x) else None
                for x in limites_roc
            ],
        }

        resultado["curva_precisao_recall"] = {
            "precisao": precisao.tolist(),
            "recall": recall.tolist(),
            "limiares": limites_pr.tolist(),
        }

    tn, fp, fn, tp = (
        np.asarray(resultado["matriz_confusao"]).ravel()
    )

    resultado["taxa_falsos_positivos"] = (
        float(fp / (fp + tn))
        if fp + tn else None
    )

    resultado["taxa_falsos_negativos"] = (
        float(fn / (fn + tp))
        if fn + tp else None
    )

    return resultado


def medir_latencia(
    funcao,
    repeticoes=20,
    aquecimento=5,
    sincronizar=None,
):
    """Mede latencia por chamada, sem incluir carregamento."""

    if repeticoes <= 0 or aquecimento < 0:
        raise ValueError("Quantidade de repeticoes invalida.")

    sincronizar = sincronizar or (lambda: None)

    for _ in range(aquecimento):
        funcao()
        sincronizar()

    tempos = []

    for _ in range(repeticoes):

        sincronizar()
        inicio = time.perf_counter()

        funcao()

        sincronizar()

        tempos.append(
            (time.perf_counter() - inicio) * 1000
        )

    return {
        "unidade": "ms/chamada",
        "repeticoes": repeticoes,
        "aquecimento": aquecimento,
        "media": float(np.mean(tempos)),
        "mediana": float(np.median(tempos)),
        "desvio_padrao": float(np.std(tempos)),
        "p95": float(np.percentile(tempos, 95)),
    }


def plotar_curvas_treino(
    historico,
    metrica,
    destino,
    configuracao,
    n_treino,
    n_validacao,
    classe_positiva,
    unidade="proporcao",
):
    """Salva curvas de treino e validacao por epoca."""

    import matplotlib.pyplot as plt

    treino = historico[metrica]
    validacao = historico[f"val_{metrica}"]

    if len(treino) != len(validacao) or not len(treino):
        raise ValueError("Historico invalido.")

    epocas = np.arange(1, len(treino) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        epocas, treino,
        marker="o",
        label=f"Treino (n={n_treino})"
    )

    ax.plot(
        epocas, validacao,
        marker="s",
        label=f"Validacao (n={n_validacao})"
    )

    ax.set_xlabel("Epoca")
    ax.set_ylabel(f"{metrica} ({unidade})")

    ax.set_title(
        f"{configuracao}\n"
        f"Classe positiva: {classe_positiva}"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(destino, dpi=180)
    plt.close(fig)
