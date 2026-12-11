"""Auditoria exploratoria em grupos sinteticos controlados."""

import numpy as np
import pandas as pd

from avaliacao.metricas import metricas_binarias
from avaliacao.limiares import recomendar_acoes


def auditar_subgrupos(
    dados,
    limiar,
    config=None,
):

    obrigatorias = {
        "grupo",
        "rotulo",
        "probabilidade",
    }

    if not obrigatorias.issubset(dados.columns):
        raise ValueError("Colunas obrigatorias ausentes.")

    if dados.empty:
        raise ValueError("Auditoria vazia.")

    linhas = []

    for grupo, parte in dados.groupby("grupo"):

        y = parte["rotulo"].to_numpy()
        p = parte["probabilidade"].to_numpy()

        r = metricas_binarias(y, p, limiar)

        tn, fp, fn, tp = np.asarray(
            r["matriz_confusao"]
        ).ravel()

        linha = {
            "grupo": grupo,
            "n_amostras": len(parte),
            "n_nao_toxicos": int(tn + fp),
            "n_toxicos": int(fn + tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "acuracia": r["acuracia"],
            "precisao": r["por_classe"]["1"]["precisao"],
            "recall": r["por_classe"]["1"]["recall"],
            "f1_macro": r["f1_macro"],
            "fpr": r["taxa_falsos_positivos"],
            "fnr": r["taxa_falsos_negativos"],
            "limiar": limiar,
        }

        if config is not None:

            acoes = recomendar_acoes(p, config)

            linha["taxa_encaminhamento"] = float(
                (acoes != "liberar").mean()
            )

            linha["toxicos_liberados"] = int(
                ((y == 1) & (acoes == "liberar")).sum()
            )

            linha["nao_toxicos_encaminhados"] = int(
                ((y == 0) & (acoes != "liberar")).sum()
            )

        linhas.append(linha)

    return pd.DataFrame(linhas)


def comparar_pares(dados, limiar):
    """Compara escores e decisoes de pares controlados."""

    obrigatorias = {
        "par_id",
        "grupo",
        "rotulo",
        "probabilidade",
    }

    if not obrigatorias.issubset(dados.columns):
        raise ValueError("Colunas obrigatorias ausentes.")

    linhas = []

    for par_id, parte in dados.groupby("par_id"):

        if len(parte) != 2:
            raise ValueError(
                "Cada par deve conter duas variantes."
            )

        if parte["rotulo"].nunique() != 1:
            raise ValueError(
                "O rotulo deve ser preservado no par."
            )

        if parte["grupo"].nunique() != 2:
            raise ValueError(
                "O par deve comparar dois grupos."
            )

        a, b = list(
            parte.itertuples(index=False)
        )

        pa = float(a.probabilidade)
        pb = float(b.probabilidade)

        linhas.append({
            "par_id": par_id,
            "grupo_a": a.grupo,
            "grupo_b": b.grupo,
            "rotulo": int(a.rotulo),
            "probabilidade_a": pa,
            "probabilidade_b": pb,
            "diferenca_b_menos_a": pb - pa,
            "diferenca_absoluta": abs(pb - pa),
            "mudanca_classificacao": bool(
                (pa >= limiar) != (pb >= limiar)
            ),
            "limiar": limiar,
        })

    return pd.DataFrame(linhas)
