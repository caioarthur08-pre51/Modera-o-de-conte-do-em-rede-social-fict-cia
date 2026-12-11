"""Graficos de avaliacao com metadados explicitos."""

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plotar_avaliacao(
    resultado,
    destino,
    modelo,
    particao,
    nomes_classes,
):

    fig, eixos = plt.subplots(1, 3, figsize=(17, 5))

    matriz = np.asarray(
        resultado["matriz_confusao"]
    )

    ax = eixos[0]

    imagem = ax.imshow(matriz, cmap="Blues")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                str(matriz[i, j]),
                ha="center",
                va="center",
                fontsize=15,
                color=(
                    "white"
                    if matriz[i, j] > matriz.max() / 2
                    else "black"
                ),
            )

    ax.set_xticks([0, 1], nomes_classes)
    ax.set_yticks([0, 1], nomes_classes)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title("Matriz de confusao (amostras)")

    fig.colorbar(imagem, ax=ax, shrink=0.8)

    ax = eixos[1]

    if resultado["roc"] is not None:

        roc = resultado["roc"]

        ax.plot(
            roc["fpr"],
            roc["tpr"],
            label=f"AUC = {resultado['auc']:.4f}",
        )

        ax.legend()

    else:
        ax.text(
            0.5, 0.5,
            "ROC indefinida",
            ha="center",
        )

    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curva ROC (proporcao)")
    ax.grid(alpha=0.25)

    ax = eixos[2]

    pr = resultado["curva_precisao_recall"]

    if pr is not None:

        ax.plot(
            pr["recall"],
            pr["precisao"],
            label="Precisao x recall",
        )

        prevalencia = (
            resultado["por_classe"]["1"]["suporte"]
            / resultado["n_amostras"]
        )

        ax.axhline(
            prevalencia,
            linestyle="--",
            color="gray",
            label=f"Prevalencia = {prevalencia:.3f}",
        )

        ax.legend()

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisao")
    ax.set_title("Curva PR (proporcao)")
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"{modelo} | Particao: {particao} | "
        f"n={resultado['n_amostras']}\n"
        f"Classe positiva: {nomes_classes[1]} | "
        f"Limiar binario: {resultado['limiar']:.3f}"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(destino, dpi=180)
    plt.close(fig)


def plotar_limiares(tabela, config, destino):

    fig, ax = plt.subplots(figsize=(11, 6))

    for coluna, nome in [
        ("precisao", "Precisao"),
        ("recall", "Recall"),
        ("f1_toxica", "F1 toxica"),
    ]:
        ax.plot(
            tabela["limiar"],
            tabela[coluna],
            label=nome,
        )

    ax.axvline(
        config["limiar_liberacao"],
        color="green",
        linestyle="--",
        label="Limiar de liberacao",
    )

    ax.axvline(
        config["limiar_binario_f1"],
        color="black",
        linestyle=":",
        label="Melhor F1 binario",
    )

    ax.axvline(
        config["bloqueio_experimental"]["limiar"],
        color="red",
        linestyle="--",
        label="Bloqueio experimental (desabilitado)",
    )

    ax.axhline(
        0.90,
        color="gray",
        linestyle=":",
        label="Meta de 90%",
    )

    ax.set_xlabel("Limiar do escore de toxicidade")
    ax.set_ylabel("Metrica (proporcao)")
    ax.set_ylim(0, 1.05)

    ax.set_title(
        f"{config['modelo']} | Validacao | "
        f"n={config['n_amostras']}\n"
        "Classe positiva: toxica"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(destino, dpi=180)
    plt.close(fig)
