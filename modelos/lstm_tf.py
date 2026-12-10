"""Modelo LSTM para classificação textual em TensorFlow."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def criar_modelo(
    vocab_size: int,
    max_len: int,
    embedding_dim: int = 128,
    unidades_lstm: int = 64,
    dropout: float = 0.3,
    learning_rate: float = 0.001
):
    """Constrói e compila uma LSTM binária."""

    modelo = keras.Sequential([
        keras.Input(
            shape=(max_len,),
            dtype="int32"
        ),

        layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=True,
            name="embedding"
        ),

        layers.LSTM(
            unidades_lstm,
            name="lstm"
        ),

        layers.Dropout(
            dropout,
            name="dropout"
        ),

        layers.Dense(
            1,
            activation="sigmoid",
            name="saida"
        )
    ], name="lstm_tensorflow")

    modelo.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return modelo
