"""Etapa 02: regra de rótulo, anonimização, duplicatas, divisões disjuntas."""

import numpy as np
import pandas as pd
import pytest

from dados import bots_sinteticos as bots
from dados import texto_toldbr as told
from dados.imagens_cifar10 import contagens_cifar10, indices_validacao, para_binario


def _votos(**kw):
    base = {c: [0] for c in told.CATEGORIAS}
    base.update({k: [v] for k, v in kw.items()})
    return pd.DataFrame(base)


def test_regra_maioria_em_uma_categoria():
    assert told.rotulo_toxico(_votos(insult=2))[0] == 1
    assert told.rotulo_toxico(_votos(obscene=3))[0] == 1
    # votos espalhados em categorias diferentes não somam
    assert told.rotulo_toxico(_votos(insult=1, obscene=1, racism=1))[0] == 0


def test_regra_coluna_ausente():
    with pytest.raises(ValueError):
        told.rotulo_toxico(pd.DataFrame({"insult": [2]}))


def test_anonimizar_identificadores():
    t = told.anonimizar("oi @fulano veja https://x.com/a e mande para a@b.com ou (86) 99999-1234")
    assert "@fulano" not in t and "https" not in t and "a@b.com" not in t
    assert "99999" not in t
    for marcador in ("<usuario>", "<url>", "<email>", "<telefone>"):
        assert marcador in t


def test_documento_excluido():
    assert told.tem_documento("meu cpf 123.456.789-09")
    assert not told.tem_documento("comprei 3 pães")


def test_chave_normalizada_ignora_rt_acento_e_repeticao():
    a = told.chave_normalizada("RT <usuario> Que AÇÃO boaaaaa!!!")
    b = told.chave_normalizada("que acao boaa")
    assert a == b


def test_quase_duplicatas_no_mesmo_grupo():
    textos = [
        "rt <usuario> o jogo de ontem foi muito bom demais",
        "o jogo de ontem foi muito bom demais!!",
        "o jogo de ontem foi muito bom demaiss",
        "receita de bolo de cenoura com cobertura",
        "",
    ]
    g = told.agrupar_duplicatas(textos)
    assert g[0] == g[1] == g[2]
    assert g[3] != g[0] and g[4] != g[0]


def test_divisao_por_grupo_e_disjunta():
    rng = np.random.default_rng(0)
    grupos = np.repeat(np.arange(400), rng.integers(1, 4, 400))
    rotulos = (rng.random(len(grupos)) < 0.2).astype(int)
    part = told.dividir_por_grupo(grupos, rotulos)
    tabela = pd.DataFrame({"g": grupos, "p": part})
    assert tabela.groupby("g")["p"].nunique().max() == 1
    assert set(part) == {"treino", "validacao", "teste"}


def test_divisao_tamanhos_diferentes():
    with pytest.raises(ValueError):
        told.dividir_por_grupo(np.arange(3), np.zeros(2))


def test_cifar_politica_e_validacao():
    assert list(para_binario(np.arange(10))) == [0, 0, 1, 1, 0, 1, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        para_binario(np.array([10]))
    y = np.repeat(np.arange(10), 5000)
    val = indices_validacao(y)
    assert len(val) == 5000 and len(np.unique(val)) == 5000
    assert np.all(np.bincount(y[val]) == 500)  # estratificado: 500 por classe
    c = contagens_cifar10(y, np.repeat(np.arange(10), 1000), val)
    assert c.loc["treino", "permitida"] == 13500 and c.loc["teste", "permitida"] == 3000


def test_bots_reprodutiveis_e_disjuntos():
    a, b = bots.gerar_contas(semente=1), bots.gerar_contas(semente=1)
    pd.testing.assert_frame_equal(a, b)
    part = bots.dividir(a)
    assert part.notna().all() and part.value_counts()["treino"] == int(0.7 * len(a))


def test_bots_escala_so_do_treino():
    with pytest.raises(ValueError):
        bots.ajustar_escala(np.empty((0, 4)))
    x = np.array([[1.0, 5.0], [3.0, 5.0]])
    media, desvio = bots.ajustar_escala(x)
    assert np.allclose(media, [2, 5]) and np.allclose(desvio, [1, 1])  # desvio 0 vira 1
