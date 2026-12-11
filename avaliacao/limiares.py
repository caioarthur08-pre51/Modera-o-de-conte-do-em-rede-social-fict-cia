"""Calibracao de recomendacoes exclusivamente na validacao."""

import numpy as np
import pandas as pd

from avaliacao.metricas import metricas_binarias


def calibrar_limiares(
    y,
    probabilidades,
    particao="validacao",
    recall_minimo=0.90,
    precisao_minima=0.90,
    minimo_bloqueios=30,
):

    if particao != "validacao":
        raise ValueError(
            "Calibracao permitida apenas na validacao."
        )

    y = np.asarray(y)
    p = np.asarray(probabilidades, dtype=float)

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "A calibracao exige as duas classes."
        )

    linhas = []

    for limiar in np.linspace(0, 1, 201):

        r = metricas_binarias(y, p, limiar)

        tn, fp, fn, tp = np.asarray(
            r["matriz_confusao"]
        ).ravel()

        linhas.append({
            "limiar": float(limiar),
            "precisao": r["por_classe"]["1"]["precisao"],
            "recall": r["por_classe"]["1"]["recall"],
            "f1_toxica": r["por_classe"]["1"]["f1"],
            "f1_macro": r["f1_macro"],
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "sinalizados": int(fp + tp),
        })

    tabela = pd.DataFrame(linhas)

    candidatos_liberacao = tabela[
        tabela["recall"] >= recall_minimo
    ]

    inferior = float(
        candidatos_liberacao["limiar"].max()
    )

    candidatos_bloqueio = tabela[
        (tabela["limiar"] > inferior)
        & (tabela["precisao"] >= precisao_minima)
        & (tabela["sinalizados"] >= minimo_bloqueios)
    ]

    if candidatos_bloqueio.empty:
        superior = None
    else:
        superior = float(
            candidatos_bloqueio.sort_values(
                ["sinalizados", "precisao", "limiar"],
                ascending=[False, False, False],
            ).iloc[0]["limiar"]
        )

    melhor_f1 = tabela.sort_values(
        ["f1_toxica", "precisao", "limiar"],
        ascending=False,
    ).iloc[0]

    config = {
        "particao_calibracao": particao,
        "classe_positiva": "toxico",
        "n_amostras": len(y),
        "limiar_liberacao": inferior,
        "limiar_bloqueio": superior,
        "limiar_binario_f1": float(
            melhor_f1["limiar"]
        ),
        "meta_recall": recall_minimo,
        "meta_precisao": precisao_minima,
        "minimo_bloqueios": minimo_bloqueios,
        "meta_bloqueio_atingida": superior is not None,
        "passo_limiares": 0.005,
        "bloqueio_automatico": False,
    }

    return config, tabela


def recomendar_acoes(probabilidades, config):

    p = np.asarray(probabilidades, dtype=float)

    if not np.isfinite(p).all():
        raise ValueError("Probabilidades invalidas.")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilidades fora de [0,1].")

    inferior = config["limiar_liberacao"]
    superior = config["limiar_bloqueio"]

    if not 0 <= inferior <= 1:
        raise ValueError("Limiar inferior invalido.")

    if superior is not None:
        if not inferior < superior <= 1:
            raise ValueError("Limiar superior invalido.")

    acoes = np.full(
        p.shape,
        "revisar",
        dtype="<U20",
    )

    acoes[p < inferior] = "liberar"

    if superior is not None:
        acoes[p >= superior] = "bloquear"

    return acoes


def resumir_acoes(y, probabilidades, config):

    y = np.asarray(y)
    acoes = recomendar_acoes(probabilidades, config)

    if len(y) == 0 or y.shape != acoes.shape:
        raise ValueError("Rotulos incompativeis.")

    resultado = {}

    for acao in ("liberar", "revisar", "bloquear"):

        mascara = acoes == acao

        resultado[acao] = {
            "total": int(mascara.sum()),
            "percentual": float(mascara.mean() * 100),
            "nao_toxicos": int(
                (mascara & (y == 0)).sum()
            ),
            "toxicos": int(
                (mascara & (y == 1)).sum()
            ),
        }

    resultado["fila_revisao_humana"] = {
        "total": int((acoes != "liberar").sum()),
        "percentual": float(
            (acoes != "liberar").mean() * 100
        ),
    }

    return resultado
