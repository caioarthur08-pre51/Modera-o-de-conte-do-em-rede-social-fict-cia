
"""Avaliação complementar dos modelos BERTimbau."""

import gc

import numpy as np
import torch

from dados.pipeline_textual import carregar_particao

from modelos.inferencia_bert import (
    carregar_bert,
    prever_textos
)


def obter_probabilidades(
    estrategia,
    batch_size=32
):

    textos, rotulos = carregar_particao(
        "validacao"
    )

    modelo, tokenizador, dispositivo = (
        carregar_bert(estrategia)
    )

    probabilidades = []

    for inicio in range(
        0,
        len(textos),
        batch_size
    ):

        lote = textos[
            inicio:inicio + batch_size
        ]

        probs = prever_textos(
            lote,
            modelo,
            tokenizador,
            dispositivo
        )

        probabilidades.extend(probs.tolist())

    probabilidades = np.asarray(
        probabilidades
    )

    rotulos = np.asarray(rotulos)

    assert len(probabilidades) == len(rotulos)

    assert np.isfinite(probabilidades).all()

    del modelo
    del tokenizador

    gc.collect()
    torch.cuda.empty_cache()

    return rotulos, probabilidades
