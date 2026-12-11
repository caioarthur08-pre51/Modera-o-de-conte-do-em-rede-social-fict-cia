"""Avaliacao final da CNN sem recalibracao."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import hashlib
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from dados.imagens_cifar10 import (
    obter_cifar10,
    _ler_lote,
    para_binario,
)

from dados.preparar import BRUTOS

from modelos.cnn_tf import (
    carregar_modelo,
    prever_lote,
    CAMINHO_MODELO,
)

from avaliacao.metricas import metricas_binarias
from avaliacao.graficos import plotar_avaliacao


RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / "experimentos" / "etapa08"
GRAFICOS = RAIZ / "experimentos" / "graficos"

DESTINO = PASTA / "cnn_metricas_teste.json"

HASH_ESPERADO = (
    "914fb4181336f9dc83657190c1534e125a"
    "26bb1b0f5f25ef495ef0adee6c4525"
)


def avaliar_final():

    if DESTINO.exists():
        raise RuntimeError(
            "Teste final ja realizado. "
            "Utilize o resultado salvo."
        )

    registro = json.loads(
        (PASTA / "cnn_metricas_validacao.json")
        .read_text()
    )

    validacao = registro["metricas"]

    hash_atual = hashlib.sha256(
        Path(CAMINHO_MODELO).read_bytes()
    ).hexdigest()

    if hash_atual != HASH_ESPERADO:
        raise RuntimeError("Checkpoint alterado.")

    if hash_atual != validacao["checkpoint_sha256"]:
        raise RuntimeError(
            "Checkpoint diferente da validacao."
        )

    limiar = float(validacao["limiar"])

    if limiar != 0.5:
        raise RuntimeError("Limiar alterado.")

    tf.keras.utils.set_random_seed(42)

    pasta = Path(obter_cifar10(BRUTOS))

    arquivo = pasta / "test_batch"

    if not arquivo.exists():
        raise FileNotFoundError(arquivo)

    x, classes = _ler_lote(arquivo)
    y = para_binario(classes)

    if len(y) != 10000:
        raise RuntimeError("Tamanho inesperado.")

    if np.bincount(y, minlength=2).tolist() != [
        7000, 3000
    ]:
        raise RuntimeError(
            "Distribuicao de classes inesperada."
        )

    modelo, info = carregar_modelo()

    if float(info.get("limiar", 0.5)) != limiar:
        raise RuntimeError(
            "Limiar do modelo divergente."
        )

    inicio = time.perf_counter()

    probabilidades = prever_lote(modelo, x)

    tempo = time.perf_counter() - inicio

    resultado = metricas_binarias(
        y,
        probabilidades,
        limiar=limiar,
    )

    resultado.update({
        "modelo": "e04_cnn_sem_aumento",
        "particao": "teste",
        "classe_positiva_nome": "permitida",
        "dispositivo": "cpu",
        "seed": 42,
        "unidade_metricas": "proporcao",
        "checkpoint_sha256": hash_atual,
        "teste_utilizado": True,
        "recalibracao_no_teste": False,
        "tempo_inferencia_total_s": tempo,
        "limiar_definido_antes_do_teste": True,
    })

    with DESTINO.open("x", encoding="utf-8") as f:
        json.dump(
            resultado,
            f,
            indent=2,
            ensure_ascii=False,
        )

    plotar_avaliacao(
        resultado,
        GRAFICOS / "etapa08_cnn_teste.png",
        "e04_cnn_sem_aumento",
        "teste",
        ["Fora da politica", "Permitida"],
    )

    return resultado


if __name__ == "__main__":

    resultado = avaliar_final()

    for chave, valor in resultado.items():

        if chave not in [
            "roc",
            "curva_precisao_recall",
        ]:
            print(chave, ":", valor)

    print("\nTeste final CNN concluido.")
    print("Recalibracao: NAO")
