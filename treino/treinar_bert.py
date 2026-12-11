
"""Treinamento e avaliação das estratégias BERTimbau."""

import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torch.optim import AdamW

from dados.pipeline_bert import (
    carregar_tokenizador,
    preparar_particao,
    MODEL_ID,
    REVISION,
    MAX_LEN
)

from modelos.bert import (
    criar_modelo,
    contar_parametros,
    ESTRATEGIAS,
    LEARNING_RATES
)

from avaliacao.metricas_textuais import calcular_metricas

from treino.registro import (
    registrar_execucao,
    versoes
)


RAIZ = Path(__file__).resolve().parents[1]

PASTA_MODELOS = RAIZ / "modelos_salvos"
PASTA_RESULTADOS = RAIZ / "experimentos"
PASTA_GRAFICOS = PASTA_RESULTADOS / "graficos"

SEMENTE = 42
EPOCAS = 3
BATCH_SIZE = 16
LIMIAR = 0.5


def fixar_semente():

    random.seed(SEMENTE)
    np.random.seed(SEMENTE)
    torch.manual_seed(SEMENTE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEMENTE)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sincronizar(dispositivo):

    if dispositivo.type == "cuda":
        torch.cuda.synchronize()


def avaliar(modelo, loader, dispositivo):

    modelo.eval()

    perdas = 0.0
    total = 0

    probabilidades = []
    rotulos_reais = []

    with torch.no_grad():

        for ids, mascara, rotulos in loader:

            ids = ids.to(dispositivo)
            mascara = mascara.to(dispositivo)
            rotulos = rotulos.to(dispositivo)

            with torch.autocast(
                device_type=dispositivo.type,
                dtype=torch.float16,
                enabled=dispositivo.type == "cuda"
            ):

                saida = modelo(
                    input_ids=ids,
                    attention_mask=mascara,
                    labels=rotulos
                )

            probs = torch.softmax(
                saida.logits.float(),
                dim=1
            )[:, 1]

            perdas += saida.loss.item() * len(rotulos)
            total += len(rotulos)

            probabilidades.extend(
                probs.cpu().tolist()
            )

            rotulos_reais.extend(
                rotulos.cpu().tolist()
            )

    metricas = calcular_metricas(
        rotulos_reais,
        probabilidades,
        limiar=LIMIAR
    )

    return perdas / total, metricas


def medir_latencia(modelo, amostra, dispositivo):

    modelo.eval()

    ids = amostra[0].unsqueeze(0).to(dispositivo)

    mascara = amostra[1].unsqueeze(0).to(dispositivo)

    def inferir():

        with torch.no_grad():

            saida = modelo(
                input_ids=ids,
                attention_mask=mascara
            )

            return torch.softmax(
                saida.logits.float(),
                dim=1
            )[:, 1].cpu().numpy()

    for _ in range(10):
        inferir()

    sincronizar(dispositivo)

    inicio = time.perf_counter()

    for _ in range(100):
        inferir()

    sincronizar(dispositivo)

    return (
        (time.perf_counter() - inicio)
        / 100
        * 1000
    )


def gerar_grafico(estrategia, historico):

    PASTA_GRAFICOS.mkdir(
        parents=True,
        exist_ok=True
    )

    epocas = range(
        1,
        len(historico["loss_treino"]) + 1
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        epocas,
        historico["loss_treino"],
        marker="o",
        label="Treinamento"
    )

    plt.plot(
        epocas,
        historico["loss_validacao"],
        marker="o",
        label="Validação"
    )

    plt.xlabel("Época")
    plt.ylabel("Loss")

    plt.title(
        f"BERTimbau — {estrategia}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS /
        f"bert_{estrategia}_loss.png",
        dpi=150
    )

    plt.close()


def treinar_bert(
    estrategia,
    epocas=EPOCAS,
    batch_size=BATCH_SIZE
):

    fixar_semente()

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    PASTA_MODELOS.mkdir(
        parents=True,
        exist_ok=True
    )

    PASTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Estratégia:", estrategia, flush=True)
    print("Dispositivo:", dispositivo, flush=True)

    tokenizador = carregar_tokenizador()

    treino = preparar_particao(
        "treino",
        tokenizador
    )

    validacao = preparar_particao(
        "validacao",
        tokenizador
    )

    gerador = torch.Generator()

    gerador.manual_seed(SEMENTE)

    loader_treino = DataLoader(
        treino,
        batch_size=batch_size,
        shuffle=True,
        generator=gerador
    )

    loader_validacao = DataLoader(
        validacao,
        batch_size=batch_size,
        shuffle=False
    )

    modelo = criar_modelo(
        estrategia
    ).to(dispositivo)

    parametros = contar_parametros(modelo)

    learning_rate = LEARNING_RATES[estrategia]

    otimizador = AdamW(
        [
            p for p in modelo.parameters()
            if p.requires_grad
        ],
        lr=learning_rate,
        weight_decay=0.01
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=dispositivo.type == "cuda"
    )

    historico = {
        "loss_treino": [],
        "loss_validacao": [],
        "f1_toxica": [],
        "precisao": [],
        "recall": []
    }

    print("Parâmetros:", parametros, flush=True)
    print("Learning rate:", learning_rate, flush=True)

    sincronizar(dispositivo)

    inicio = time.perf_counter()

    for epoca in range(epocas):

        modelo.train()

        # Desativar dropout nas partes congeladas.
        if estrategia == "congelado":

            modelo.bert.eval()

        elif estrategia == "fine_tuning":

            modelo.bert.eval()

            for camada in modelo.bert.encoder.layer[-2:]:
                camada.train()

        perda_total = 0.0
        total = 0

        for passo, lote in enumerate(
            loader_treino,
            start=1
        ):

            ids, mascara, rotulos = [
                tensor.to(dispositivo)
                for tensor in lote
            ]

            otimizador.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type=dispositivo.type,
                dtype=torch.float16,
                enabled=dispositivo.type == "cuda"
            ):

                saida = modelo(
                    input_ids=ids,
                    attention_mask=mascara,
                    labels=rotulos
                )

                perda = saida.loss

            scaler.scale(perda).backward()

            scaler.unscale_(otimizador)

            torch.nn.utils.clip_grad_norm_(
                [
                    p for p in modelo.parameters()
                    if p.requires_grad
                ],
                max_norm=1.0
            )

            scaler.step(otimizador)
            scaler.update()

            perda_total += (
                perda.item() * len(rotulos)
            )

            total += len(rotulos)

            if passo % 100 == 0:

                print(
                    f"Época {epoca + 1}/{epocas} | "
                    f"Passo {passo}/{len(loader_treino)} | "
                    f"Loss: {perda_total / total:.4f}",
                    flush=True
                )

        loss_treino = perda_total / total

        loss_validacao, metricas = avaliar(
            modelo,
            loader_validacao,
            dispositivo
        )

        historico["loss_treino"].append(
            loss_treino
        )

        historico["loss_validacao"].append(
            loss_validacao
        )

        for chave in [
            "f1_toxica",
            "precisao",
            "recall"
        ]:

            historico[chave].append(
                metricas[chave]
            )

        print(
            f"\nÉPOCA {epoca + 1}/{epocas} | "
            f"Loss treino: {loss_treino:.4f} | "
            f"Loss validação: {loss_validacao:.4f} | "
            f"F1 tóxica: {metricas['f1_toxica']:.4f}\n",
            flush=True
        )

    sincronizar(dispositivo)

    tempo_treino = (
        time.perf_counter() - inicio
    )

    latencia = medir_latencia(
        modelo,
        validacao[0],
        dispositivo
    )

    checkpoint = (
        PASTA_MODELOS /
        f"bert_{estrategia}.pt"
    )

    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "estrategia": estrategia,
            "model_id": MODEL_ID,
            "revision": REVISION,
            "max_len": MAX_LEN,
            "limiar": LIMIAR
        },
        checkpoint
    )

    resultado = {
        "modelo": f"bert_{estrategia}",
        "estrategia": estrategia,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "licenca": "MIT",
        "seed": SEMENTE,
        "epocas": epocas,
        "batch_size": batch_size,
        "max_len": MAX_LEN,
        "learning_rate": learning_rate,
        "limiar": LIMIAR,
        "particao": "validacao",
        "n_amostras": len(validacao),
        "dispositivo": str(dispositivo),
        "versoes": versoes(
            "torch",
            "transformers",
            "numpy",
            "scikit-learn"
        ),
        "parametros": parametros["total"],
        "parametros_treinaveis": parametros["treinaveis"],
        "parametros_congelados": parametros["congelados"],
        "tempo_treino_s": tempo_treino,
        "latencia_ms": latencia,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "historico": historico,
        **metricas
    }

    caminho = (
        PASTA_RESULTADOS /
        f"bert_{estrategia}_resultado.json"
    )

    caminho.write_text(
        json.dumps(
            resultado,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    registrar_execucao({
        "execucao": f"bert_{estrategia}_seed42",
        "etapa": 6,
        "item": estrategia,
        "modelo": f"bert_{estrategia}",
        "seed": SEMENTE,
        "particao": "validacao",
        "n_amostras": len(validacao),
        "dispositivo": str(dispositivo),
        "versoes": resultado["versoes"],
        "tempo_treino_s": tempo_treino,
        "latencia_ms": latencia,
        "acuracia": metricas["acuracia"],
        "precisao": metricas["precisao"],
        "recall": metricas["recall"],
        "f1_macro": metricas["f1_macro"],
        "f1_toxica": metricas["f1_toxica"],
        "auc": metricas["auc"],
        "observacoes": (
            f"epocas={epocas}; "
            f"batch={batch_size}; "
            f"lr={learning_rate}; "
            f"max_len={MAX_LEN}"
        )
    })

    gerar_grafico(
        estrategia,
        historico
    )

    print(
        json.dumps(
            resultado,
            indent=2,
            ensure_ascii=False
        ),
        flush=True
    )

    del modelo
    del otimizador
    del scaler

    gc.collect()
    torch.cuda.empty_cache()

    return resultado
