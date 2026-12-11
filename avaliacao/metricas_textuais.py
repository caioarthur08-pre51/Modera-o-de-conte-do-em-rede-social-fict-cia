"""Métricas compartilhadas para classificação de toxicidade."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def calcular_metricas(
    y_real,
    probabilidades,
    limiar=0.5
):
    """Calcula métricas de classificação binária."""

    y_real = np.asarray(y_real).reshape(-1)

    probabilidades = np.asarray(
        probabilidades
    ).reshape(-1)

    y_pred = (
        probabilidades >= limiar
    ).astype(int)

    auc = None

    if len(np.unique(y_real)) == 2:
        auc = float(
            roc_auc_score(
                y_real,
                probabilidades
            )
        )

    return {
        "acuracia": float(
            accuracy_score(y_real, y_pred)
        ),

        "precisao": float(
            precision_score(
                y_real,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_real,
                y_pred,
                zero_division=0
            )
        ),

        "f1_toxica": float(
            f1_score(
                y_real,
                y_pred,
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y_real,
                y_pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),

        "auc": auc,

        "matriz_confusao": confusion_matrix(
            y_real,
            y_pred,
            labels=[0, 1]
        ).tolist()
    }
