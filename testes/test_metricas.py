import numpy as np
import pytest

from avaliacao.metricas import (
    metricas_classificacao,
    metricas_binarias,
    medir_latencia,
)


def test_classificacao_perfeita():
    r = metricas_binarias(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert r["acuracia"] == 1
    assert r["f1_macro"] == 1
    assert r["auc"] == 1
    assert r["matriz_confusao"] == [[2, 0], [0, 2]]


def test_matriz_com_erros():
    r = metricas_binarias(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.2, 0.9],
    )

    assert r["matriz_confusao"] == [[1, 1], [1, 1]]
    assert r["f1_macro"] == pytest.approx(0.5)
    assert r["taxa_falsos_positivos"] == 0.5
    assert r["taxa_falsos_negativos"] == 0.5


def test_classe_positiva_ausente():
    r = metricas_binarias(
        [0, 0, 0],
        [0.1, 0.2, 0.3],
    )

    assert r["matriz_confusao"] == [[3, 0], [0, 0]]
    assert r["por_classe"]["1"]["suporte"] == 0
    assert r["por_classe"]["1"]["recall"] == 0
    assert r["f1_macro"] == 0.5
    assert r["auc"] is None
    assert r["roc"] is None
    assert r["taxa_falsos_negativos"] is None


def test_classe_negativa_ausente():
    r = metricas_binarias(
        [1, 1],
        [0.8, 0.9],
    )

    assert r["matriz_confusao"] == [[0, 0], [0, 2]]
    assert r["auc"] is None
    assert r["taxa_falsos_positivos"] is None


def test_denominador_zero():
    r = metricas_binarias(
        [0, 1],
        [0.1, 0.2],
    )

    assert r["por_classe"]["1"]["precisao"] == 0
    assert r["por_classe"]["1"]["recall"] == 0
    assert r["por_classe"]["1"]["f1"] == 0


def test_limiar_inclusivo():
    r = metricas_binarias(
        [0, 1],
        [0.49, 0.5],
        limiar=0.5,
    )

    assert r["acuracia"] == 1


def test_multiclasse():
    r = metricas_classificacao(
        [0, 1, 2],
        [0, 1, 2],
        classes=(0, 1, 2),
    )

    assert r["f1_macro"] == 1
    assert r["matriz_confusao"] == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


@pytest.mark.parametrize(
    "y,p",
    [
        ([], []),
        ([0, 1], [0.5]),
        ([0, 2], [0.1, 0.9]),
        ([0, 1], [np.nan, 0.9]),
        ([0, 1], [0.1, 1.5]),
        ([0, 1], [-0.1, 0.9]),
    ],
)
def test_entradas_invalidas(y, p):
    with pytest.raises(ValueError):
        metricas_binarias(y, p)


def test_limiar_invalido():
    with pytest.raises(ValueError):
        metricas_binarias(
            [0, 1],
            [0.1, 0.9],
            limiar=1.5,
        )


def test_latencia():
    chamadas = []

    def operacao():
        chamadas.append(1)

    r = medir_latencia(
        operacao,
        repeticoes=5,
        aquecimento=2,
    )

    assert len(chamadas) == 7
    assert r["repeticoes"] == 5
    assert r["media"] >= 0
    assert r["p95"] >= 0
    assert r["unidade"] == "ms/chamada"


def test_latencia_repeticoes_invalidas():
    with pytest.raises(ValueError):
        medir_latencia(
            lambda: None,
            repeticoes=0,
        )
