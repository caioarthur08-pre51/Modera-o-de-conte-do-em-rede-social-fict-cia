
import pytest
import torch

from dados.pipeline_bert import (
    carregar_tokenizador,
    tokenizar_textos,
    MAX_LEN
)

from modelos.bert import (
    criar_modelo,
    contar_parametros,
    ESTRATEGIAS,
    LEARNING_RATES
)


@pytest.fixture(scope="module")
def tokenizador():

    return carregar_tokenizador()


def test_dimensao_tokenizacao(tokenizador):

    resultado = tokenizar_textos(
        ["Bom dia!", "Olá!"],
        tokenizador
    )

    assert resultado["input_ids"].shape == (
        2, MAX_LEN
    )

    assert resultado["attention_mask"].shape == (
        2, MAX_LEN
    )


def test_entrada_vazia(tokenizador):

    resultado = tokenizar_textos(
        [""],
        tokenizador
    )

    ids = resultado["input_ids"][0]

    mascara = resultado["attention_mask"][0]

    assert ids[0].item() == tokenizador.cls_token_id

    assert ids[1].item() == tokenizador.sep_token_id

    assert mascara.sum().item() == 2


def test_padding(tokenizador):

    resultado = tokenizar_textos(
        ["Olá"],
        tokenizador
    )

    assert (
        resultado["attention_mask"][0][-1].item()
        == 0
    )


def test_truncamento(tokenizador):

    resultado = tokenizar_textos(
        ["palavra " * 1000],
        tokenizador
    )

    assert resultado["input_ids"].shape == (
        1, MAX_LEN
    )

    assert (
        resultado["attention_mask"].sum().item()
        == MAX_LEN
    )


def test_estrategias():

    assert ESTRATEGIAS == (
        "aleatorio",
        "congelado",
        "fine_tuning"
    )


def test_learning_rates():

    assert (
        LEARNING_RATES["fine_tuning"]
        < LEARNING_RATES["congelado"]
    )

    assert (
        LEARNING_RATES["fine_tuning"]
        < LEARNING_RATES["aleatorio"]
    )


def test_estrategia_invalida():

    with pytest.raises(ValueError):

        criar_modelo("inexistente")


@pytest.mark.parametrize(
    "estrategia,esperado",
    [
        ("aleatorio", 108924674),
        ("congelado", 1538),
        ("fine_tuning", 14177282)
    ]
)
def test_parametros_treinaveis(
    estrategia,
    esperado
):

    modelo = criar_modelo(estrategia)

    parametros = contar_parametros(modelo)

    assert parametros["total"] == 108924674

    assert parametros["treinaveis"] == esperado

    del modelo


def test_saida_classificacao(tokenizador):

    modelo = criar_modelo("aleatorio")

    modelo.eval()

    entradas = tokenizar_textos(
        ["Bom dia!"],
        tokenizador
    )

    with torch.no_grad():

        saida = modelo(
            input_ids=entradas["input_ids"],
            attention_mask=entradas["attention_mask"]
        )

    assert saida.logits.shape == (1, 2)

    probs = torch.softmax(
        saida.logits,
        dim=1
    )

    assert torch.isfinite(probs).all()

    assert torch.allclose(
        probs.sum(dim=1),
        torch.ones(1)
    )
