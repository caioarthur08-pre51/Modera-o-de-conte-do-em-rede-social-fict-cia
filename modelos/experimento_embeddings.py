
"""Reproduz a calibracao sintetica e a projecao PCA."""

import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from modelos.inferencia_bert import carregar_bert
from modelos.embeddings import extrair_embeddings

RAIZ = Path(__file__).resolve().parents[1]


def main():

    os.chdir(RAIZ)

    pasta = Path("experimentos/embeddings")

    df_pares = pd.read_csv(
        pasta / "pares_validacao_sinteticos.csv"
    )

    modelo, tokenizador, dispositivo = carregar_bert(
        "fine_tuning"
    )

    checkpoint = Path(
        "modelos_salvos/bert_fine_tuning.pt"
    )

    with checkpoint.open("rb") as arquivo:
        checkpoint_sha256 = hashlib.file_digest(
            arquivo, "sha256"
        ).hexdigest()

    with np.load(
        "dados/processados/indice_embeddings_treino.npz",
        allow_pickle=False,
    ) as indice:

        assert indice["particao"].item() == "treino"

        assert (
            indice["checkpoint_sha256"].item()
            == checkpoint_sha256
        )

        assert (
            indice["pooling"].item()
            == "mean_tokens_validos_incluindo_cls_sep"
        )

        assert indice["normalizacao"].item() == "L2"

        embeddings_treino = indice["embeddings"]
        rotulos_indice = indice["rotulos"]

    import json
    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        accuracy_score,
        confusion_matrix,
    )

    vetores_a = extrair_embeddings(
        df_pares["texto_a"].tolist(),
        modelo,
        tokenizador,
        dispositivo,
    )

    vetores_b = extrair_embeddings(
        df_pares["texto_b"].tolist(),
        modelo,
        tokenizador,
        dispositivo,
    )

    scores = np.clip(
        np.sum(vetores_a * vetores_b, axis=1),
        -1,
        1,
    )

    df_pares["similaridade"] = scores

    y = df_pares["rotulo"].to_numpy()

    resultados = []

    for limiar in np.linspace(0, 1, 201):

        pred = (scores >= limiar).astype(int)

        resultados.append({
            "limiar": round(float(limiar), 3),
            "precisao": precision_score(
                y, pred, zero_division=0
            ),
            "recall": recall_score(
                y, pred, zero_division=0
            ),
            "f1": f1_score(
                y, pred, zero_division=0
            ),
            "acuracia": accuracy_score(y, pred),
        })

    df_limiares = pd.DataFrame(resultados)

    melhor = df_limiares.sort_values(
        ["f1", "precisao", "limiar"],
        ascending=[False, False, False],
    ).iloc[0]

    limiar_similaridade = float(melhor["limiar"])

    predicoes = (
        scores >= limiar_similaridade
    ).astype(int)

    df_pares["predicao"] = predicoes
    df_pares["acerto"] = y == predicoes

    matriz = confusion_matrix(
        y, predicoes, labels=[0, 1]
    )

    configuracao = {
        "modelo": "BERTimbau fine_tuning",
        "checkpoint_sha256": checkpoint_sha256,
        "pooling": "mean_tokens_validos_incluindo_cls_sep",
        "normalizacao": "L2",
        "metrica": "similaridade_cosseno",
        "origem_calibracao": "pares_sinteticos",
        "total_pares": len(df_pares),
        "criterio": "maximo F1, precisao e limiar",
        "limiar": limiar_similaridade,
        "precisao": float(melhor["precisao"]),
        "recall": float(melhor["recall"]),
        "f1": float(melhor["f1"]),
        "acuracia": float(melhor["acuracia"]),
        "matriz_confusao": matriz.tolist(),
        "particao_indice": "treino",
        "particao_teste_utilizada": False,
    }

    with (pasta / "limiar_similaridade.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            configuracao, f,
            indent=4, ensure_ascii=False
        )

    df_limiares.to_csv(
        pasta / "calibracao_limiares.csv",
        index=False,
    )

    df_pares.to_csv(
        pasta / "resultados_pares_sinteticos.csv",
        index=False,
    )

    print("Limiar escolhido:", limiar_similaridade)
    print("Precisao:", round(melhor["precisao"], 4))
    print("Recall:", round(melhor["recall"], 4))
    print("F1:", round(melhor["f1"], 4))
    print("Acuracia:", round(melhor["acuracia"], 4))

    print("\nMatriz de confusao:")
    print(matriz)

    print("\nErros encontrados:")

    erros = df_pares.loc[
        ~df_pares["acerto"],
        ["texto_a", "texto_b", "rotulo",
         "similaridade", "predicao"]
    ]

    print(erros.to_string(index=False))

    print("\nResultados salvos com sucesso!")

    import matplotlib.pyplot as plt
    import json

    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split

    SEED = 42

    indices = np.arange(len(embeddings_treino))

    indices_amostra, _ = train_test_split(
        indices,
        train_size=2000,
        random_state=SEED,
        stratify=rotulos_indice,
    )

    amostra = embeddings_treino[indices_amostra]
    rotulos_amostra = rotulos_indice[indices_amostra]

    pca = PCA(
        n_components=2,
        random_state=SEED,
        svd_solver="randomized",
    )

    projecao = pca.fit_transform(amostra)

    variancia = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(10, 7))

    classes = [
        (0, "Nao toxico", "#2563EB"),
        (1, "Toxico", "#DC2626"),
    ]

    for classe, nome, cor in classes:

        mascara = rotulos_amostra == classe

        ax.scatter(
            projecao[mascara, 0],
            projecao[mascara, 1],
            label=f"{nome} (n={mascara.sum()})",
            color=cor,
            alpha=0.55,
            s=18,
            edgecolors="none",
        )

    ax.set_title(
        "Projecao PCA dos embeddings BERTimbau\n"
        "Amostra estratificada da particao de treino",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel(
        f"Componente principal 1 ({variancia[0]:.2%})"
    )

    ax.set_ylabel(
        f"Componente principal 2 ({variancia[1]:.2%})"
    )

    ax.legend()
    ax.grid(alpha=0.15)

    fig.text(
        0.5,
        0.02,
        "A projecao 2D nao preserva integralmente "
        "as distancias do espaco original de 768 dimensoes.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    caminho_grafico = Path(
        "experimentos/graficos/embeddings_pca.png"
    )

    caminho_grafico.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        caminho_grafico,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    info_pca = {
        "metodo": "PCA",
        "seed": SEED,
        "particao": "treino",
        "total_amostras": len(amostra),
        "nao_toxicos": int(sum(rotulos_amostra == 0)),
        "toxicos": int(sum(rotulos_amostra == 1)),
        "dimensao_original": 768,
        "dimensao_projetada": 2,
        "variancia_pc1": float(variancia[0]),
        "variancia_pc2": float(variancia[1]),
        "variancia_total": float(variancia.sum()),
        "teste_utilizado": False,
    }

    with (pasta / "pca_info.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(info_pca, f, indent=4)

    print("Amostras:", len(amostra))
    print("Nao toxicos:", sum(rotulos_amostra == 0))
    print("Toxicos:", sum(rotulos_amostra == 1))

    print("Variancia PC1:", f"{variancia[0]:.2%}")
    print("Variancia PC2:", f"{variancia[1]:.2%}")
    print("Variancia total:", f"{variancia.sum():.2%}")

    print("Grafico salvo em:", caminho_grafico)
    print("PCA concluido sem utilizar a particao de teste.")


if __name__ == "__main__":
    main()
