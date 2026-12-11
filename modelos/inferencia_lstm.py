
"""Recarregamento e inferência das LSTMs."""

from pathlib import Path

import numpy as np

from dados.pipeline_textual import PipelineTextual


RAIZ = Path(__file__).resolve().parents[1]

PASTA = RAIZ / "modelos_salvos"


def prever_tensorflow(textos):

    import tensorflow as tf

    pipeline = PipelineTextual.carregar(
        PASTA / "pipeline_lstm.json"
    )

    modelo = tf.keras.models.load_model(
        PASTA / "lstm_tf.keras",
        compile=False
    )

    entradas = pipeline.transformar(
        textos
    ).astype(np.int32)

    probabilidades = modelo.predict(
        entradas,
        verbose=0
    ).reshape(-1)

    return probabilidades


def prever_pytorch(textos):

    import torch

    from modelos.lstm_torch import LSTMTorch

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    pipeline = PipelineTextual.carregar(
        PASTA / "pipeline_lstm.json"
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

    entradas = torch.tensor(
        pipeline.transformar(textos),
        dtype=torch.long,
        device=dispositivo
    )

    with torch.no_grad():

        probabilidades = torch.sigmoid(
            modelo(entradas)
        )

    return probabilidades.cpu().reshape(-1).numpy()
