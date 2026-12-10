
"""Recarregamento e inferência dos modelos BERTimbau."""

from pathlib import Path

import torch

from modelos.bert import criar_modelo

from dados.pipeline_bert import (
    carregar_tokenizador,
    tokenizar_textos,
    MODEL_ID,
    REVISION,
    MAX_LEN
)


RAIZ = Path(__file__).resolve().parents[1]


def carregar_bert(estrategia):

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    caminho = (
        RAIZ / "modelos_salvos" /
        f"bert_{estrategia}.pt"
    )

    checkpoint = torch.load(
        caminho,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_id"] == MODEL_ID
    assert checkpoint["revision"] == REVISION
    assert checkpoint["max_len"] == MAX_LEN
    assert checkpoint["estrategia"] == estrategia

    modelo = criar_modelo("aleatorio")

    modelo.load_state_dict(
        checkpoint["state_dict"]
    )

    modelo = modelo.to(dispositivo)

    modelo.eval()

    tokenizador = carregar_tokenizador()

    return modelo, tokenizador, dispositivo


def prever_textos(
    textos,
    modelo,
    tokenizador,
    dispositivo
):

    entradas = tokenizar_textos(
        textos,
        tokenizador
    )

    with torch.no_grad():

        saida = modelo(
            input_ids=entradas["input_ids"].to(dispositivo),
            attention_mask=entradas["attention_mask"].to(dispositivo)
        )

        probabilidades = torch.softmax(
            saida.logits.float(),
            dim=1
        )[:, 1]

    return probabilidades.cpu().numpy()
