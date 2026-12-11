"""Avaliacao e interpretacao da CNN na validacao."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from dados.imagens_cifar10 import (
    obter_cifar10,
    _ler_lote,
    para_binario,
)

from dados.preparar import BRUTOS, DIVISOES

from modelos.cnn_tf import (
    carregar_modelo,
    prever_lote,
    CAMINHO_MODELO,
)

from avaliacao.metricas import (
    metricas_binarias,
    medir_latencia,
)

from avaliacao.graficos import plotar_avaliacao

from avaliacao.interpretacao_imagem import grad_cam


PASTA = Path("experimentos/etapa08")
GRAFICOS = Path("experimentos/graficos")

CLASSES = ["Fora da politica", "Permitida"]


def carregar_validacao_imagens():

    pasta = obter_cifar10(BRUTOS)

    lotes = [
        _ler_lote(pasta / f"data_batch_{i}")
        for i in range(1, 6)
    ]

    x_original = np.concatenate(
        [lote[0] for lote in lotes]
    )

    y_original = np.concatenate(
        [lote[1] for lote in lotes]
    )

    indices = pd.read_csv(
        DIVISOES / "cifar10_validacao_indices.csv"
    )["indice_treino_original"].to_numpy()

    assert len(indices) == 5000
    assert len(np.unique(indices)) == 5000

    return (
        x_original[indices],
        para_binario(y_original[indices]),
    )


def main():

    PASTA.mkdir(parents=True, exist_ok=True)
    GRAFICOS.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(42)

    x, y = carregar_validacao_imagens()

    modelo, info = carregar_modelo()

    limiar = float(info.get("limiar", 0.5))

    probabilidades = prever_lote(modelo, x)

    resultado = metricas_binarias(
        y,
        probabilidades,
        limiar=limiar,
    )

    resultado.update({
        "modelo": info.get("execucao"),
        "particao": "validacao",
        "classe_positiva_nome": "permitida",
        "dispositivo": "cpu",
        "seed": 42,
        "unidade_metricas": "proporcao",
        "teste_utilizado": False,
    })

    with open(CAMINHO_MODELO, "rb") as f:
        resultado["checkpoint_sha256"] = (
            hashlib.file_digest(f, "sha256").hexdigest()
        )

    plotar_avaliacao(
        resultado,
        GRAFICOS / "etapa08_cnn_validacao.png",
        modelo=info.get("execucao", "CNN TensorFlow"),
        particao="validacao",
        nomes_classes=CLASSES,
    )

    pred = (probabilidades >= limiar).astype(int)

    categorias = {
        "Acerto": (y == 1) & (pred == 1),
        "Falso positivo": (y == 0) & (pred == 1),
        "Falso negativo": (y == 1) & (pred == 0),
    }

    exemplos = []

    fig, eixos = plt.subplots(
        3, 3,
        figsize=(11, 11),
    )

    for linha, (nome, mascara) in enumerate(
        categorias.items()
    ):

        candidatos = np.flatnonzero(mascara)

        if not len(candidatos):
            raise RuntimeError(
                f"Sem exemplos de {nome}"
            )

        # Primeiro exemplo na ordem fixa da validacao.
        idx = int(candidatos[0])

        interpretacao = grad_cam(
            modelo,
            x[idx],
            classe_alvo=int(pred[idx]),
        )

        mapa = interpretacao["mapa"]

        assert np.isfinite(mapa).all()

        eixos[linha, 0].imshow(x[idx])
        eixos[linha, 0].set_title(
            f"{nome}\nReal: {CLASSES[y[idx]]}"
        )

        calor = eixos[linha, 1].imshow(
            mapa,
            cmap="jet",
            vmin=0,
            vmax=1,
        )

        eixos[linha, 1].set_title(
            "Grad-CAM | conv3"
        )

        eixos[linha, 2].imshow(x[idx])

        eixos[linha, 2].imshow(
            mapa,
            cmap="jet",
            alpha=0.4,
            vmin=0,
            vmax=1,
        )

        eixos[linha, 2].set_title(
            f"Prevista: {CLASSES[pred[idx]]}\n"
            f"P(permitida)={probabilidades[idx]:.3f}"
        )

        for ax in eixos[linha]:
            ax.axis("off")

        exemplos.append({
            "tipo": nome,
            "indice_na_validacao": idx,
            "classe_real": CLASSES[y[idx]],
            "classe_prevista": CLASSES[pred[idx]],
            "probabilidade_permitida": float(
                probabilidades[idx]
            ),
            "classe_alvo_gradcam": CLASSES[
                interpretacao["classe_alvo"]
            ],
            "mapa_nulo": interpretacao["mapa_nulo"],
            "camada": "conv3",
        })

    fig.suptitle(
        f"{info.get('execucao')} | Validacao\n"
        "Classe positiva: permitida | Limiar: "
        f"{limiar} | 3 exemplos de 5000 imagens\n"
        "Intensidade Grad-CAM normalizada: 0 a 1",
        fontsize=13,
    )

    fig.subplots_adjust(
        top=0.86,
        bottom=0.09,
        hspace=0.35,
    )

    barra = fig.add_axes(
        [0.25, 0.04, 0.5, 0.015]
    )

    fig.colorbar(
        calor,
        cax=barra,
        orientation="horizontal",
    )

    fig.savefig(
        GRAFICOS / "etapa08_cnn_gradcam.png",
        dpi=180,
    )

    plt.close(fig)

    latencia = medir_latencia(
        lambda: modelo(
            x[:1].astype(np.float32),
            training=False,
        ).numpy(),
        repeticoes=30,
        aquecimento=5,
    )

    latencia.update({
        "modelo": info.get("execucao"),
        "particao": "validacao",
        "classe_positiva": "permitida",
        "dispositivo": "cpu",
        "batch_size": 1,
        "n_imagens_distintas": 1,
    })

    registro = {
        "metricas": resultado,
        "exemplos_gradcam": exemplos,
        "latencia": latencia,
        "criterio_selecao_exemplos": (
            "Primeiro exemplo de cada categoria "
            "na ordem fixa da validacao."
        ),
        "limitacao": (
            "Grad-CAM indica regioes associadas ao "
            "escore da classe alvo. Nao demonstra "
            "causalidade nem intencao do modelo."
        ),
    }

    (PASTA / "cnn_metricas_validacao.json").write_text(
        json.dumps(
            registro,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=== METRICAS CNN ===")

    for chave in [
        "n_amostras",
        "acuracia",
        "f1_macro",
        "auc",
        "matriz_confusao",
        "por_classe",
    ]:
        print(chave, ":", resultado[chave])

    print("\n=== EXEMPLOS GRAD-CAM ===")
    print(json.dumps(exemplos, indent=2))

    print("\n=== LATENCIA CNN ===")
    print(json.dumps(latencia, indent=2))

    print("\nTeste utilizado: NAO")


if __name__ == "__main__":
    main()
