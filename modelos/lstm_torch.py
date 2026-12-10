"""Modelo LSTM para classificação textual em PyTorch."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMTorch(nn.Module):
    """Rede LSTM para classificação binária."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        unidades_lstm: int = 64,
        dropout: float = 0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=unidades_lstm,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.saida = nn.Linear(
            unidades_lstm,
            1
        )

    def forward(self, x):
        """Executa a propagação direta da rede."""

        comprimentos = (
            (x != 0)
            .sum(dim=1)
            .clamp(min=1)
            .cpu()
        )

        embeddings = self.embedding(x)

        sequencias = pack_padded_sequence(
            embeddings,
            comprimentos,
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(sequencias)

        representacao = hidden[-1]

        representacao = self.dropout(
            representacao
        )

        logits = self.saida(
            representacao
        ).squeeze(-1)

        return logits

    def prever_probabilidade(self, x):
        """Converte os logits em probabilidades."""

        return torch.sigmoid(self.forward(x))
