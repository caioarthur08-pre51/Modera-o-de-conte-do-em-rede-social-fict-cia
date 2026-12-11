"""Regras operacionais e persistência, sem carregar pesos grandes nos testes."""

import sqlite3

import pytest

from dominio.fila_revisao import adicionar, decidir, listar
from dominio.fluxo_moderacao import decidir_imagem, decidir_texto


def test_texto_sem_bloqueio_automatico():
    config = {"limiar_liberacao": 0.08, "limiar_bloqueio": None}
    assert decidir_texto(0.079, config) == "liberar"
    assert decidir_texto(0.08, config) == "revisar"
    assert decidir_texto(0.99, config) == "revisar"


def test_imagem_faixa_incerteza():
    config = {"limiar_confianca_revisao": 0.63, "limiar_classe_permitida": 0.5}
    assert decidir_imagem(0.5, config) == "revisar"
    assert decidir_imagem(0.9, config) == "liberar"
    assert decidir_imagem(0.1, config) == "restringir"


def test_fila_persiste_decisao_e_nao_armazena_conteudo(tmp_path):
    db = tmp_path / "fila.sqlite3"
    caso = adicionar("texto", 0.6, "triagem textual incerta", db)
    assert len(listar(db)) == 1
    assert decidir(caso, "liberar", db)
    assert not decidir(caso, "restringir", db)
    assert listar(db) == []
    assert listar(db, "resolvido")[0]["decisao"] == "liberar"
    with sqlite3.connect(db) as conexao:
        colunas = {linha[1] for linha in conexao.execute("PRAGMA table_info(casos)")}
    assert "texto" not in colunas and "imagem" not in colunas and "caminho" not in colunas


def test_fila_rejeita_dados_invalidos(tmp_path):
    db = tmp_path / "fila.sqlite3"
    with pytest.raises(ValueError):
        adicionar("texto", 1.2, "incerto", db)
    with pytest.raises(ValueError):
        decidir("inexistente", "censurar", db)
