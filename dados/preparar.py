"""Orquestra a etapa 02: obtém, rotula, divide e escreve as contagens.

Uso: `python main.py preparar-dados [--conjuntos toldbr cifar10 bots]`
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dados.bots_sinteticos import preparar_bots
from dados.imagens_cifar10 import preparar_cifar10
from dados.texto_toldbr import preparar_toldbr
from treino.semente import SEMENTE_PADRAO

PASTA_DADOS = Path(__file__).resolve().parent
BRUTOS = PASTA_DADOS / "brutos"
PROCESSADOS = PASTA_DADOS / "processados"
DIVISOES = PASTA_DADOS / "divisoes"
CONJUNTOS = ("toldbr", "cifar10", "bots")


def _tabela_markdown(titulo: str, tabela: pd.DataFrame) -> str:
    tabela = tabela.copy()
    tabela["total"] = tabela.sum(axis=1)
    tabela.loc["total"] = tabela.sum()
    colunas = ["partição", *tabela.columns]
    linhas = [f"### {titulo}", "", "| " + " | ".join(colunas) + " |", "|" + "---|" * len(colunas)]
    for indice, linha in tabela.iterrows():
        linhas.append("| " + " | ".join([str(indice), *(str(int(v)) for v in linha)]) + " |")
    return "\n".join(linhas) + "\n"


def preparar_dados(conjuntos=CONJUNTOS, semente: int = SEMENTE_PADRAO) -> dict[str, pd.DataFrame]:
    preparadores = {
        "toldbr": lambda: preparar_toldbr(BRUTOS, PROCESSADOS, DIVISOES, semente),
        "cifar10": lambda: preparar_cifar10(BRUTOS, DIVISOES, semente),
        "bots": lambda: preparar_bots(PROCESSADOS, DIVISOES, semente),
    }
    contagens = {}
    for nome in conjuntos:
        print(f"\n== {nome} ==")
        contagens[nome] = preparadores[nome]()
        print(contagens[nome])
        (DIVISOES / f"{nome}_contagens.md").write_text(
            _tabela_markdown(nome, contagens[nome]), encoding="utf-8"
        )
    return contagens
