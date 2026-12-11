"""Interpretacao exploratoria por pesos de atencao.

A atencao nao representa causalidade nem mede
necessariamente a importancia de cada token.
"""

import numpy as np
import torch


def interpretar_atencao(
    texto,
    modelo,
    tokenizador,
    dispositivo,
):

    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("Texto invalido.")

    entradas = tokenizador(
        texto,
        truncation=True,
        max_length=128,
        return_tensors="pt",
        return_attention_mask=True,
    )

    entradas = {
        k: v.to(dispositivo)
        for k, v in entradas.items()
    }

    modelo.eval()

    with torch.inference_mode():

        saida = modelo(
            **entradas,
            output_attentions=True,
            return_dict=True,
        )

        probabilidade = torch.softmax(
            saida.logits.float(),
            dim=-1,
        )[0, 1].item()

        if saida.attentions is None:
            raise RuntimeError(
                "Modelo nao retornou pesos de atencao."
            )

        # Ultima camada: media das cabecas,
        # considerando a consulta do token CLS.
        pesos = (
            saida.attentions[-1][0]
            .float()
            .mean(dim=0)[0]
            .cpu()
            .numpy()
        )

    ids = entradas["input_ids"][0].cpu().tolist()

    tokens = tokenizador.convert_ids_to_tokens(ids)

    especiais = set(tokenizador.all_special_ids)

    mascara = np.array([
        token_id not in especiais
        for token_id in ids
    ])

    tokens_validos = [
        token
        for token, valido in zip(tokens, mascara)
        if valido
    ]

    pesos_validos = pesos[mascara]

    soma = pesos_validos.sum()

    if soma > 0:
        pesos_validos = pesos_validos / soma

    return {
        "probabilidade_toxicidade": float(probabilidade),
        "tokens": tokens_validos,
        "pesos": pesos_validos.tolist(),
        "metodo": (
            "Atencao CLS da ultima camada, "
            "media das cabecas, sem tokens especiais"
        ),
        "limitacao": (
            "Pesos de atencao nao demonstram "
            "causalidade nem importancia causal."
        ),
    }
