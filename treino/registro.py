"""Registro das execuções em experimentos/resultados.csv.

Cada execução tem um id estável (ex.: `e03_mlp_bots_relu`). Rodar de novo
SUBSTITUI a linha daquele id, em vez de duplicar, para o CSV sempre refletir
a última execução reproduzível.
"""

from __future__ import annotations

import csv
import platform
from importlib import metadata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = RAIZ / "experimentos" / "resultados.csv"
GRAFICOS = RAIZ / "experimentos" / "graficos"
COLUNAS = [
    "execucao", "etapa", "item", "modelo", "seed", "particao", "n_amostras",
    "dispositivo", "versoes", "tempo_treino_s", "latencia_ms", "acuracia",
    "precisao", "recall", "f1_macro", "f1_toxica", "auc", "observacoes",
]


def versoes(*pacotes: str) -> str:
    partes = [f"python={platform.python_version()}"]
    for p in pacotes:
        try:
            partes.append(f"{p}={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            pass
    return ";".join(partes)


def _formatar(valor):
    if isinstance(valor, float):
        return f"{valor:.4f}"
    return "" if valor is None else valor


def registrar_execucao(linha: dict, arquivo: Path = ARQUIVO) -> None:
    desconhecidas = set(linha) - set(COLUNAS)
    if desconhecidas:
        raise ValueError(f"Colunas desconhecidas: {desconhecidas}")
    if "execucao" not in linha:
        raise ValueError("Toda execução precisa de um id em 'execucao'")
    linhas = []
    if arquivo.exists():
        with open(arquivo, newline="", encoding="utf-8") as f:
            linhas = [l for l in csv.DictReader(f) if l["execucao"] != linha["execucao"]]
    linhas.append({c: _formatar(linha.get(c)) for c in COLUNAS})
    with open(arquivo, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
