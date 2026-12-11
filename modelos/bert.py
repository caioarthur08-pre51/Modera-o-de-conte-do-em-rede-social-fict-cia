
"""Estratégias de treinamento com BERTimbau Base."""

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification
)

from dados.pipeline_bert import MODEL_ID, REVISION


ESTRATEGIAS = (
    "aleatorio",
    "congelado",
    "fine_tuning"
)

LEARNING_RATES = {
    "aleatorio": 1e-4,
    "congelado": 1e-3,
    "fine_tuning": 2e-5
}


def criar_modelo(estrategia):

    if estrategia not in ESTRATEGIAS:
        raise ValueError(
            f"Estratégia inválida: {estrategia}"
        )

    config = AutoConfig.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        num_labels=2,
        id2label={
            0: "nao_toxico",
            1: "toxico"
        },
        label2id={
            "nao_toxico": 0,
            "toxico": 1
        }
    )

    # Estratégia 1: inicialização aleatória
    if estrategia == "aleatorio":

        modelo = (
            AutoModelForSequenceClassification
            .from_config(config)
        )

        return modelo

    # Estratégias com pesos pré-treinados
    modelo = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_ID,
            revision=REVISION,
            config=config
        )
    )

    # Congelar todo o encoder BERT
    for parametro in modelo.bert.parameters():
        parametro.requires_grad = False

    # Estratégia 3: descongelar as últimas
    # duas camadas do encoder
    if estrategia == "fine_tuning":

        for camada in modelo.bert.encoder.layer[-2:]:

            for parametro in camada.parameters():
                parametro.requires_grad = True

    return modelo


def contar_parametros(modelo):

    total = sum(
        p.numel()
        for p in modelo.parameters()
    )

    treinaveis = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    return {
        "total": total,
        "treinaveis": treinaveis,
        "congelados": total - treinaveis
    }
