
"""Recuperação das probabilidades de validação das LSTMs."""

from pathlib import Path

import numpy as np

from dados.pipeline_textual import (
    PipelineTextual,
    carregar_particao
)

RAIZ = Path(__file__).resolve().parents[1]

PASTA = RAIZ / "modelos_salvos"


def preparar_validacao():

    pipeline = PipelineTextual.carregar(
        PASTA / "pipeline_lstm.json"
    )

    textos, rotulos = carregar_particao(
        "validacao"
    )

    entradas = pipeline.transformar(textos)

    return entradas, rotulos


def obter_probabilidades_tf():

    import tensorflow as tf

    X, y = preparar_validacao()

    modelo = tf.keras.models.load_model(
        PASTA / "lstm_tf.keras",
        compile=False
    )

    probabilidades = modelo.predict(
        X.astype(np.int32),
        batch_size=64,
        verbose=0
    ).reshape(-1)

    return y, probabilidades


def obter_probabilidades_torch():

    import torch

    from modelos.lstm_torch import LSTMTorch

    X, y = preparar_validacao()

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        PASTA / "lstm_torch.pt",
        map_location="cpu",
        weights_only=True
    )

    modelo = LSTMTorch(
        vocab_size=checkpoint["vocab_size"]
    )

    modelo.load_state_dict(
        checkpoint["state_dict"]
    )

    modelo = modelo.to(dispositivo)

    modelo.eval()

    probabilidades = []

    with torch.no_grad():

        for inicio in range(0, len(X), 64):

            lote = torch.tensor(
                X[inicio:inicio + 64],
                dtype=torch.long,
                device=dispositivo
            )

            probs = torch.sigmoid(
                modelo(lote)
            )

            probabilidades.extend(
                probs.cpu().reshape(-1).tolist()
            )

    return y, np.asarray(probabilidades)
