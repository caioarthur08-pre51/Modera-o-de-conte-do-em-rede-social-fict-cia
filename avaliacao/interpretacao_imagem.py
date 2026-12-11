"""Interpretacao visual por Grad-CAM."""

import numpy as np
import tensorflow as tf


def grad_cam(modelo, imagem, classe_alvo=None):

    imagem = np.asarray(
        imagem,
        dtype=np.float32,
    )

    if imagem.shape == (32, 32, 3):
        imagem = imagem[None, ...]

    if imagem.shape != (1, 32, 32, 3):
        raise ValueError(
            "Formato de imagem invalido."
        )

    entrada = tf.convert_to_tensor(imagem)

    camada_alvo = "conv3"

    ativacoes = None

    with tf.GradientTape() as tape:

        x = entrada

        for camada in modelo.layers:

            if isinstance(
                camada,
                tf.keras.layers.InputLayer,
            ):
                continue

            x = camada(x, training=False)

            if camada.name == camada_alvo:

                ativacoes = x

                tape.watch(ativacoes)

        if ativacoes is None:
            raise RuntimeError(
                "Camada conv3 nao encontrada."
            )

        probabilidade = tf.reshape(x, [-1])[0]

        p = float(probabilidade.numpy())

        if classe_alvo is None:
            classe_alvo = int(p >= 0.5)

        if classe_alvo not in (0, 1):
            raise ValueError("Classe alvo invalida.")

        escore = (
            probabilidade
            if classe_alvo == 1
            else 1.0 - probabilidade
        )

    gradientes = tape.gradient(
        escore,
        ativacoes,
    )

    if gradientes is None:
        raise RuntimeError(
            "Gradientes indisponiveis."
        )

    pesos = tf.reduce_mean(
        gradientes,
        axis=(0, 1, 2),
    )

    mapa = tf.reduce_sum(
        ativacoes[0] * pesos,
        axis=-1,
    )

    mapa = tf.nn.relu(mapa)

    maximo = tf.reduce_max(mapa)

    mapa_nulo = bool(
        maximo.numpy() <= 0
    )

    mapa = tf.math.divide_no_nan(
        mapa,
        maximo,
    )

    mapa = tf.image.resize(
        mapa[None, ..., None],
        (32, 32),
    )[0, ..., 0]

    mapa = mapa.numpy()

    if not np.isfinite(mapa).all():
        raise RuntimeError(
            "Mapa Grad-CAM invalido."
        )

    return {
        "mapa": mapa,
        "classe_alvo": int(classe_alvo),
        "probabilidade_permitida": p,
        "camada": camada_alvo,
        "mapa_nulo": mapa_nulo,
    }
