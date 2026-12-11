"""Demonstracao reproduzivel da busca por similaridade."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from modelos.inferencia_bert import carregar_bert
from modelos.embeddings import (
    extrair_embeddings,
    BuscadorSimilares,
)

RAIZ = Path(__file__).resolve().parents[1]

BASE_SINTETICA = [
    "O parque estará aberto no domingo.",
    "O parque funcionará normalmente no domingo.",
    "O parque estará fechado no domingo.",
    "O restaurante oferece almoço vegetariano.",
    "Meu computador precisa de manutenção.",
    "A equipe venceu o campeonato ontem.",
    "A biblioteca recebeu novos livros.",
    "O aeroporto inaugurou um novo terminal.",
]


def main():

    parser = argparse.ArgumentParser(
        description="Busca por comentarios semelhantes."
    )

    parser.add_argument(
        "--texto",
        default="O parque vai abrir no domingo.",
    )

    parser.add_argument(
        "--k", type=int, default=5
    )

    parser.add_argument(
        "--indice",
        choices=["sintetico", "treino"],
        default="sintetico",
    )

    args = parser.parse_args()

    caminho_config = (
        RAIZ / "experimentos/embeddings"
        / "limiar_similaridade.json"
    )

    config = json.loads(
        caminho_config.read_text(encoding="utf-8")
    )

    checkpoint = (
        RAIZ / "modelos_salvos/bert_fine_tuning.pt"
    )

    with checkpoint.open("rb") as arquivo:
        sha256 = hashlib.file_digest(
            arquivo, "sha256"
        ).hexdigest()

    if sha256 != config["checkpoint_sha256"]:
        raise ValueError(
            "Checkpoint diferente do utilizado na calibracao."
        )

    modelo, tokenizador, dispositivo = carregar_bert(
        "fine_tuning"
    )

    mapa_textos = {}

    if args.indice == "sintetico":

        ids = [
            f"S{i:02d}"
            for i in range(1, len(BASE_SINTETICA) + 1)
        ]

        embeddings = extrair_embeddings(
            BASE_SINTETICA,
            modelo,
            tokenizador,
            dispositivo,
        )

        mapa_textos = dict(
            zip(ids, BASE_SINTETICA)
        )

    else:

        caminho_indice = (
            RAIZ / "dados/processados"
            / "indice_embeddings_treino.npz"
        )

        with np.load(
            caminho_indice, allow_pickle=False
        ) as indice:

            if indice["particao"].item() != "treino":
                raise ValueError("Particao invalida.")

            if indice["checkpoint_sha256"].item() != sha256:
                raise ValueError("Checkpoint incompativel.")

            if indice["pooling"].item() != config["pooling"]:
                raise ValueError("Pooling incompativel.")

            if indice["normalizacao"].item() != "L2":
                raise ValueError("Normalizacao incompativel.")

            embeddings = indice["embeddings"]
            ids = indice["ids"]

    buscador = BuscadorSimilares(
        modelo,
        tokenizador,
        dispositivo,
        embeddings,
        ids,
        config["limiar"],
    )

    resultados = buscador.buscar_similares(
        args.texto, args.k
    )

    if args.indice == "sintetico":
        for item in resultados:
            item["texto"] = mapa_textos[item["id"]]

    saida = {
        "indice": args.indice,
        "limiar": config["limiar"],
        "resultados": resultados,
        "aviso": (
            "Similaridade nao comprova autoria, "
            "toxicidade ou campanha coordenada. "
            "Necessaria revisao humana."
        ),
    }

    print(
        json.dumps(
            saida, indent=2, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
