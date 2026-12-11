
"""Pipeline textual para os experimentos com BERTimbau."""

import torch

from transformers import AutoTokenizer
from torch.utils.data import TensorDataset

from dados.pipeline_textual import carregar_particao


MODEL_ID = "neuralmind/bert-base-portuguese-cased"

REVISION = "94d69c95f98f7d5b2a8700c420230ae10def0baa"

MAX_LEN = 128


def carregar_tokenizador():

    return AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        use_fast=True
    )


def tokenizar_textos(textos, tokenizador):

    return tokenizador(
        list(textos),
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
        return_attention_mask=True
    )


def preparar_particao(nome, tokenizador):

    textos, rotulos = carregar_particao(nome)

    entradas = tokenizar_textos(
        textos,
        tokenizador
    )

    return TensorDataset(
        entradas["input_ids"],
        entradas["attention_mask"],
        torch.tensor(rotulos, dtype=torch.long)
    )
