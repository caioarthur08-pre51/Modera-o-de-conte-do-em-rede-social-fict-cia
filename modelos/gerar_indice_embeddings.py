"""Gera indice privado exclusivamente da particao de treino."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tqdm.auto import tqdm

from modelos.embeddings import extrair_embeddings
from modelos.inferencia_bert import carregar_bert

RAIZ = Path(__file__).resolve().parents[1]


def gerar_indice():

    inicio = time.perf_counter()

    caminho_dados = (
        RAIZ / "dados/processados/toldbr_treino.csv"
    )

    caminho_checkpoint = (
        RAIZ / "modelos_salvos/bert_fine_tuning.pt"
    )

    df = pd.read_csv(
        caminho_dados,
        keep_default_na=False,
        dtype={"id": str},
    )

    if df.empty or not df["id"].is_unique:
        raise ValueError("Base de treino invalida.")

    modelo, tokenizador, dispositivo = carregar_bert(
        "fine_tuning"
    )

    textos = df["texto"].astype(str).tolist()

    blocos = []

    for i in tqdm(
        range(0, len(textos), 256),
        desc="Extraindo embeddings",
    ):

        blocos.append(
            extrair_embeddings(
                textos[i:i + 256],
                modelo,
                tokenizador,
                dispositivo,
                batch_size=32,
            )
        )

    embeddings = np.concatenate(blocos, axis=0)

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings invalidos.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError("Falha na normalizacao.")

    with caminho_checkpoint.open("rb") as arquivo:
        sha256 = hashlib.file_digest(
            arquivo, "sha256"
        ).hexdigest()

    destino = (
        RAIZ / "dados/processados"
        / "indice_embeddings_treino.npz"
    )

    np.savez_compressed(
        destino,
        embeddings=embeddings,
        ids=df["id"].to_numpy(dtype=str),
        rotulos=df["rotulo"].to_numpy(dtype=np.int64),
        particao="treino",
        pooling="mean_tokens_validos_incluindo_cls_sep",
        normalizacao="L2",
        checkpoint_sha256=sha256,
    )

    print("Indice criado:", destino)
    print("Particao: treino")
    print("Formato:", embeddings.shape)
    print(
        "Tempo (s):",
        round(time.perf_counter() - inicio, 2)
    )

    return destino


if __name__ == "__main__":
    gerar_indice()
