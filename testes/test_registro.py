import csv

import pytest

from treino.registro import COLUNAS, registrar_execucao


def test_registro_substitui_mesmo_id(tmp_path):
    arq = tmp_path / "r.csv"
    registrar_execucao({"execucao": "x", "acuracia": 0.5}, arq)
    registrar_execucao({"execucao": "y", "acuracia": 0.6}, arq)
    registrar_execucao({"execucao": "x", "acuracia": 0.9}, arq)
    linhas = list(csv.DictReader(open(arq, encoding="utf-8")))
    assert [l["execucao"] for l in linhas] == ["y", "x"]
    assert linhas[-1]["acuracia"] == "0.9000" and list(linhas[0]) == COLUNAS


def test_registro_rejeita_coluna_inventada(tmp_path):
    with pytest.raises(ValueError):
        registrar_execucao({"execucao": "x", "nota": 10}, tmp_path / "r.csv")
