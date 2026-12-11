
"""Operações de avaliação e demonstração textual."""

import json

from avaliacao.metricas_textuais import (
    calcular_metricas
)


MODELOS_TEXTUAIS = (
    "lstm-tf",
    "lstm-torch",
    "bert"
)


def avaliar_textual(
    modelo,
    estrategia="fine_tuning",
    limiar=0.5
):

    if modelo == "lstm-tf":

        from avaliacao.avaliar_lstm import (
            obter_probabilidades_tf
        )

        y, probabilidades = (
            obter_probabilidades_tf()
        )

    elif modelo == "lstm-torch":

        from avaliacao.avaliar_lstm import (
            obter_probabilidades_torch
        )

        y, probabilidades = (
            obter_probabilidades_torch()
        )

    elif modelo == "bert":

        from avaliacao.avaliar_bert import (
            obter_probabilidades
        )

        y, probabilidades = (
            obter_probabilidades(estrategia)
        )

    else:

        raise ValueError(
            f"Modelo textual inválido: {modelo}"
        )

    metricas = calcular_metricas(
        y,
        probabilidades,
        limiar=limiar
    )

    resultado = {
        "modelo": modelo,
        "estrategia": (
            estrategia if modelo == "bert"
            else None
        ),
        "particao": "validacao",
        "n_amostras": len(y),
        "limiar": limiar,
        **metricas
    }

    print(json.dumps(
        resultado,
        indent=2,
        ensure_ascii=False
    ))

    return resultado


def demonstrar_textual(
    texto,
    modelo="bert",
    estrategia="fine_tuning",
    limiar=0.35
):

    if not texto.strip():

        resultado = {
            "modelo": modelo,
            "status": "entrada_vazia",
            "recomendacao": "Fornecer um texto válido."
        }

        print(json.dumps(
            resultado,
            indent=2,
            ensure_ascii=False
        ))

        return resultado

    if modelo == "lstm-tf":

        from modelos.inferencia_lstm import (
            prever_tensorflow
        )

        probabilidades = prever_tensorflow(
            [texto]
        )

    elif modelo == "lstm-torch":

        from modelos.inferencia_lstm import (
            prever_pytorch
        )

        probabilidades = prever_pytorch(
            [texto]
        )

    elif modelo == "bert":

        from modelos.inferencia_bert import (
            carregar_bert,
            prever_textos
        )

        rede, tokenizador, dispositivo = (
            carregar_bert(estrategia)
        )

        probabilidades = prever_textos(
            [texto],
            rede,
            tokenizador,
            dispositivo
        )

    else:

        raise ValueError(
            f"Modelo textual inválido: {modelo}"
        )

    probabilidade = float(probabilidades[0])

    sinalizado = probabilidade >= limiar

    resultado = {
        "modelo": modelo,
        "estrategia": (
            estrategia if modelo == "bert"
            else None
        ),
        "probabilidade_toxicidade": probabilidade,
        "limiar": limiar,
        "classe_prevista": (
            "toxico" if sinalizado
            else "nao_toxico"
        ),
        "recomendacao": (
            "Encaminhar para revisão humana"
            if sinalizado
            else "Não sinalizado pelo modelo"
        ),
        "bloqueio_automatico": False
    }

    print(json.dumps(
        resultado,
        indent=2,
        ensure_ascii=False
    ))

    return resultado
