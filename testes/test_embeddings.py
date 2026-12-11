"""Testes unitarios da etapa 07."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import modelos.embeddings as emb


@pytest.fixture
def buscador(monkeypatch):

    modelo = SimpleNamespace(
        config=SimpleNamespace(hidden_size=3)
    )

    vetores = np.array([
        [1, 0, 0],
        [0.8, 0.6, 0],
        [0, 1, 0],
        [-1, 0, 0],
    ], dtype=np.float32)

    def extrator_simulado(*args, **kwargs):
        return np.array(
            [[1, 0, 0]],
            dtype=np.float32,
        )

    monkeypatch.setattr(
        emb,
        "extrair_embeddings",
        extrator_simulado,
    )

    return emb.BuscadorSimilares(
        modelo,
        None,
        "cpu",
        vetores,
        ["A", "B", "C", "D"],
        0.855,
    )


def test_cosseno_identico():
    assert emb.similaridade_cosseno(
        [1, 0], [1, 0]
    ) == pytest.approx(1.0)


def test_cosseno_ortogonal():
    assert emb.similaridade_cosseno(
        [1, 0], [0, 1]
    ) == pytest.approx(0.0)


def test_cosseno_oposto():
    assert emb.similaridade_cosseno(
        [1, 0], [-1, 0]
    ) == pytest.approx(-1.0)


def test_cosseno_vetor_zero():
    with pytest.raises(ValueError):
        emb.similaridade_cosseno(
            [0, 0], [1, 0]
        )


def test_ordenacao(buscador):

    resultados = buscador.buscar_similares(
        "Consulta sintetica", 4
    )

    assert [r["id"] for r in resultados] == [
        "A", "B", "C", "D"
    ]


def test_limiar(buscador):

    resultados = buscador.buscar_similares(
        "Consulta sintetica", 4
    )

    assert [
        r["acima_do_limiar"]
        for r in resultados
    ] == [True, False, False, False]


def test_revisao_humana(buscador):

    resultados = buscador.buscar_similares(
        "Consulta sintetica", 4
    )

    assert all(
        r["acao"] == "revisao_humana"
        for r in resultados
    )


def test_top_k(buscador):

    assert len(
        buscador.buscar_similares("Consulta", 2)
    ) == 2


def test_k_maior_que_indice(buscador):

    assert len(
        buscador.buscar_similares("Consulta", 100)
    ) == 4


@pytest.mark.parametrize(
    "texto", ["", "   ", None]
)
def test_texto_invalido(buscador, texto):

    with pytest.raises(ValueError):
        buscador.buscar_similares(texto)


@pytest.mark.parametrize(
    "k", [0, -1, 1.5]
)
def test_k_invalido(buscador, k):

    with pytest.raises(ValueError):
        buscador.buscar_similares("Consulta", k)


def test_indice_nao_normalizado():

    modelo = SimpleNamespace(
        config=SimpleNamespace(hidden_size=3)
    )

    with pytest.raises(ValueError):

        emb.BuscadorSimilares(
            modelo,
            None,
            "cpu",
            [[2, 0, 0]],
            ["A"],
            0.855,
        )


def test_mean_pooling_e_normalizacao(monkeypatch):

    class ModeloSimulado:

        config = SimpleNamespace(hidden_size=2)

        def eval(self):
            return self

        def bert(self, **kwargs):

            return SimpleNamespace(
                last_hidden_state=torch.tensor([
                    [
                        [2.0, 0.0],
                        [0.0, 2.0],
                        [100.0, 100.0],
                    ]
                ])
            )

    def tokenizador_simulado(*args):

        return {
            "input_ids": torch.tensor([[1, 2, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0]]),
        }

    monkeypatch.setattr(
        emb,
        "tokenizar_textos",
        tokenizador_simulado,
    )

    resultado = emb.extrair_embeddings(
        ["Texto sintetico"],
        ModeloSimulado(),
        None,
        "cpu",
    )

    esperado = np.array([
        [1 / np.sqrt(2), 1 / np.sqrt(2)]
    ])

    assert resultado.shape == (1, 2)

    assert np.allclose(
        resultado, esperado, atol=1e-5
    )

    assert np.allclose(
        np.linalg.norm(resultado, axis=1),
        1.0,
    )
