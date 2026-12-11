"""Avaliacao final com configuracao congelada na validacao."""

import hashlib
import json
from pathlib import Path

import numpy as np

from avaliacao.metricas import metricas_binarias

from avaliacao.limiares import (
    resumir_acoes,
)

from avaliacao.graficos import plotar_avaliacao

from dados.pipeline_textual import carregar_particao

from modelos.inferencia_bert import (
    carregar_bert,
    prever_textos,
)


RAIZ = Path(__file__).resolve().parents[1]

PASTA = RAIZ / "experimentos" / "etapa08"

GRAFICOS = RAIZ / "experimentos" / "graficos"

CHECKPOINT = (
    RAIZ / "modelos_salvos" / "bert_fine_tuning.pt"
)


def verificar_configuracao():

    arquivo = PASTA / "limiares_moderacao.json"

    esperado = (
        PASTA / "limiares_congelados.sha256"
    ).read_text().strip().split()[0]

    atual = hashlib.sha256(
        arquivo.read_bytes()
    ).hexdigest()

    if atual != esperado:
        raise RuntimeError("Configuracao alterada.")

    config = json.loads(
        arquivo.read_text(encoding="utf-8")
    )

    if not config["limiares_congelados"]:
        raise RuntimeError("Limiares nao congelados.")

    if config["particao_calibracao"] != "validacao":
        raise RuntimeError("Calibracao invalida.")

    if config["teste_utilizado_na_calibracao"]:
        raise RuntimeError("Contaminacao do teste.")

    with CHECKPOINT.open("rb") as f:

        hash_modelo = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

    if hash_modelo != config["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint alterado.")

    return config, atual


def avaliar_final(
    modelo=None,
    tokenizador=None,
    dispositivo=None,
):

    destino = PASTA / "bert_metricas_teste.json"

    if destino.exists():
        raise RuntimeError(
            "Resultado final ja registrado. "
            "Nao repetir a avaliacao."
        )

    config, hash_config = verificar_configuracao()

    if modelo is None:

        modelo, tokenizador, dispositivo = (
            carregar_bert("fine_tuning")
        )

    textos, y = carregar_particao("teste")

    y = np.asarray(y)

    assert len(y) == 3157
    assert int((y == 0).sum()) == 2546
    assert int((y == 1).sum()) == 611

    probabilidades = []

    for inicio in range(0, len(textos), 32):

        lote = textos[inicio:inicio + 32]

        probabilidades.extend(
            prever_textos(
                lote,
                modelo,
                tokenizador,
                dispositivo,
            ).tolist()
        )

    p = np.asarray(probabilidades)

    assert len(p) == len(y)
    assert np.isfinite(p).all()

    resultado = {
        "modelo": "bert_fine_tuning",
        "particao": "teste",
        "classe_positiva": "toxico",
        "n_amostras": len(y),
        "seed": config["seed"],
        "max_len": config["max_len"],
        "dispositivo": str(dispositivo),
        "unidade": "proporcao",
        "checkpoint_sha256": (
            config["checkpoint_sha256"]
        ),
        "configuracao_sha256": hash_config,
        "limiares_recalibrados_no_teste": False,
        "classificacao_binaria": metricas_binarias(
            y,
            p,
            config["limiar_binario_f1"],
        ),
        "triagem": metricas_binarias(
            y,
            p,
            config["limiar_liberacao"],
        ),
        "acoes_operacionais": resumir_acoes(
            y,
            p,
            config,
        ),
    }

    experimental = dict(config)

    experimental["limiar_bloqueio"] = (
        config["bloqueio_experimental"]["limiar"]
    )

    experimental["bloqueio_automatico"] = True

    resultado["acoes_experimentais"] = (
        resumir_acoes(
            y,
            p,
            experimental,
        )
    )

    resultado["bloqueio_experimental_operacional"] = False

    destino.write_text(
        json.dumps(
            resultado,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return resultado


if __name__ == "__main__":

    resultado = avaliar_final()

    print(json.dumps(
        resultado,
        indent=2,
        ensure_ascii=False,
    ))
