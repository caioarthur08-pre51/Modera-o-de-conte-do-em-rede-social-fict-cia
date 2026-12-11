import numpy as np
import pandas as pd
import pytest

from avaliacao.vies import (
    auditar_subgrupos,
    comparar_pares,
)

from avaliacao.limiares import (
    calibrar_limiares,
    recomendar_acoes,
)


def dados_exemplo():

    return pd.DataFrame({
        "par_id": ["P1", "P1", "P2", "P2"],
        "grupo": ["A", "B", "A", "B"],
        "rotulo": [0, 0, 1, 1],
        "probabilidade": [0.1, 0.8, 0.9, 0.2],
    })


def test_taxas_por_subgrupo():

    r = auditar_subgrupos(
        dados_exemplo(), 0.5
    ).set_index("grupo")

    assert r.loc["A", "fpr"] == 0
    assert r.loc["A", "fnr"] == 0

    assert r.loc["B", "fpr"] == 1
    assert r.loc["B", "fnr"] == 1


def test_tamanho_subgrupos():

    r = auditar_subgrupos(
        dados_exemplo(), 0.5
    )

    assert r["n_amostras"].sum() == 4
    assert r["n_toxicos"].sum() == 2
    assert r["n_nao_toxicos"].sum() == 2


def test_mudanca_classificacao_pares():

    r = comparar_pares(
        dados_exemplo(), 0.5
    )

    assert len(r) == 2
    assert r["mudanca_classificacao"].all()


def test_par_incompleto():

    with pytest.raises(ValueError):

        comparar_pares(
            dados_exemplo().iloc[:1],
            0.5,
        )


def test_par_rotulo_inconsistente():

    dados = dados_exemplo()

    dados.loc[1, "rotulo"] = 1

    with pytest.raises(ValueError):

        comparar_pares(dados, 0.5)


def test_par_mesmo_grupo():

    dados = dados_exemplo()

    dados.loc[1, "grupo"] = "A"

    with pytest.raises(ValueError):

        comparar_pares(dados, 0.5)


def test_auditoria_vazia():

    with pytest.raises(ValueError):

        auditar_subgrupos(
            dados_exemplo().iloc[:0],
            0.5,
        )


def test_colunas_ausentes():

    with pytest.raises(ValueError):

        auditar_subgrupos(
            pd.DataFrame({"grupo": ["A"]}),
            0.5,
        )


def test_calibracao_proibida_no_teste():

    with pytest.raises(ValueError):

        calibrar_limiares(
            [0, 1],
            [0.1, 0.9],
            particao="teste",
        )


def test_calibracao_classe_ausente():

    with pytest.raises(ValueError):

        calibrar_limiares(
            [0, 0],
            [0.1, 0.2],
        )


def test_acoes_sem_bloqueio():

    config, _ = calibrar_limiares(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        minimo_bloqueios=30,
    )

    acoes = recomendar_acoes(
        np.array([0.0, 1.0]),
        config,
    )

    assert list(acoes) == [
        "liberar",
        "revisar",
    ]


def test_escore_invalido():

    config, _ = calibrar_limiares(
        [0, 1],
        [0.1, 0.9],
    )

    with pytest.raises(ValueError):

        recomendar_acoes(
            np.array([1.5]),
            config,
        )
