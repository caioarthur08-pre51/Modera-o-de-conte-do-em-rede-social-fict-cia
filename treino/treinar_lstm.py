"""Treinamento e comparação das LSTMs em TF e PyTorch."""

import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from dados.pipeline_textual import (
    PipelineTextual,
    carregar_particao
)

from avaliacao.metricas_textuais import calcular_metricas
from treino.registro import registrar_execucao, versoes


RAIZ = Path(__file__).resolve().parents[1]

PASTA_MODELOS = RAIZ / "modelos_salvos"
PASTA_RESULTADOS = RAIZ / "experimentos"
PASTA_GRAFICOS = PASTA_RESULTADOS / "graficos"

EPOCAS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
SEMENTE = 42
LIMIAR = 0.5


def preparar_entradas():
    """Ajusta o pipeline exclusivamente no treino."""

    textos_treino, y_treino = carregar_particao("treino")
    textos_val, y_val = carregar_particao("validacao")

    pipeline = PipelineTextual().ajustar(textos_treino)

    X_treino = pipeline.transformar(textos_treino)
    X_val = pipeline.transformar(textos_val)

    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)

    pipeline.salvar(
        PASTA_MODELOS / "pipeline_lstm.json"
    )

    return pipeline, X_treino, y_treino, X_val, y_val


def gerar_grafico(historico, nome):
    """Gera curvas de aprendizagem."""

    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

    epocas = range(1, len(historico["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epocas,
        historico["loss"],
        marker="o",
        label="Treinamento"
    )

    ax.plot(
        epocas,
        historico["val_loss"],
        marker="s",
        label="Validação"
    )

    ax.set_xlabel("Época")
    ax.set_ylabel("Binary Cross-Entropy")
    ax.set_title(f"Curva de aprendizagem - {nome}")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        PASTA_GRAFICOS / f"{nome}_loss.png",
        dpi=200
    )

    plt.close(fig)


def medir_latencia(prever, entrada, repeticoes=100):
    """Mede latência média de inferência individual."""

    for _ in range(10):
        prever(entrada)

    inicio = time.perf_counter()

    for _ in range(repeticoes):
        prever(entrada)

    duracao = time.perf_counter() - inicio

    return duracao * 1000 / repeticoes


def registrar(
    nome,
    metricas,
    tempo,
    latencia,
    parametros,
    dispositivo,
    historico,
    n_amostras,
    pacotes,
    arquivo_modelo,
    epocas
):
    """Registra métricas e detalhes do experimento."""

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    resultado = {
        "modelo": nome,
        "seed": SEMENTE,
        "epocas": epocas,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "limiar": LIMIAR,
        "particao": "validacao",
        "dispositivo": dispositivo,
        "versoes": versoes(*pacotes),
        "parametros": parametros,
        "tempo_treino_s": tempo,
        "latencia_ms": latencia,
        "checkpoint_bytes": arquivo_modelo.stat().st_size,
        "historico": historico,
        **metricas
    }

    caminho = PASTA_RESULTADOS / f"{nome}_resultado.json"

    caminho.write_text(
        json.dumps(
            resultado,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    linha = {
        "execucao": f"e05_{nome}",
        "etapa": "05",
        "item": "lstm",
        "modelo": nome,
        "seed": SEMENTE,
        "particao": "validacao",
        "n_amostras": n_amostras,
        "dispositivo": dispositivo,
        "versoes": versoes(*pacotes),
        "tempo_treino_s": tempo,
        "latencia_ms": latencia,
        "observacoes": (
            f"parametros={parametros}; "
            f"epocas={epocas}; "
            f"batch={BATCH_SIZE}; "
            f"limiar={LIMIAR}"
        )
    }

    for chave in (
        "acuracia",
        "precisao",
        "recall",
        "f1_macro",
        "f1_toxica",
        "auc"
    ):
        linha[chave] = metricas[chave]

    registrar_execucao(linha)

    gerar_grafico(historico, nome)

    print("\n===== RESULTADOS FINAIS =====")

    for chave, valor in resultado.items():
        if chave != "historico":
            print(f"{chave}: {valor}")

    return resultado


def treinar_tensorflow(epocas=EPOCAS):
    """Treina a LSTM utilizando TensorFlow."""

    import tensorflow as tf

    from modelos.lstm_tf import criar_modelo

    tf.keras.utils.set_random_seed(SEMENTE)
    tf.config.experimental.enable_op_determinism()

    pipeline, X, y, X_val, y_val = preparar_entradas()

    X = X.astype(np.int32)
    X_val = X_val.astype(np.int32)

    modelo = criar_modelo(
        vocab_size=len(pipeline.vocab),
        max_len=pipeline.max_len,
        learning_rate=LEARNING_RATE
    )

    inicio = time.perf_counter()

    historico = modelo.fit(
        X,
        y,
        validation_data=(X_val, y_val),
        epochs=epocas,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=1
    ).history

    tempo = time.perf_counter() - inicio

    probabilidades = modelo.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0
    ).reshape(-1)

    metricas = calcular_metricas(
        y_val,
        probabilidades,
        LIMIAR
    )

    entrada = tf.convert_to_tensor(X_val[:1])

    def prever(x):
        return modelo(x, training=False).numpy()

    latencia = medir_latencia(prever, entrada)

    arquivo = PASTA_MODELOS / "lstm_tf.keras"

    modelo.save(arquivo)

    dispositivo = (
        "GPU"
        if tf.config.list_physical_devices("GPU")
        else "CPU"
    )

    return registrar(
        nome="lstm_tf",
        metricas=metricas,
        tempo=tempo,
        latencia=latencia,
        parametros=modelo.count_params(),
        dispositivo=dispositivo,
        historico={
            k: [float(v) for v in valores]
            for k, valores in historico.items()
        },
        n_amostras=len(y_val),
        pacotes=("tensorflow", "keras", "numpy", "scikit-learn"),
        arquivo_modelo=arquivo,
        epocas=epocas
    )


def treinar_pytorch(epocas=EPOCAS):
    """Treina a LSTM utilizando PyTorch."""

    import random
    import torch

    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from modelos.lstm_torch import LSTMTorch

    random.seed(SEMENTE)
    np.random.seed(SEMENTE)
    torch.manual_seed(SEMENTE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEMENTE)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pipeline, X, y, X_val, y_val = preparar_entradas()

    treino = TensorDataset(
        torch.tensor(X, dtype=torch.long),
        torch.tensor(y, dtype=torch.float32)
    )

    validacao = TensorDataset(
        torch.tensor(X_val, dtype=torch.long),
        torch.tensor(y_val, dtype=torch.float32)
    )

    loader_treino = DataLoader(
        treino,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEMENTE)
    )

    loader_val = DataLoader(
        validacao,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    modelo = LSTMTorch(
        vocab_size=len(pipeline.vocab)
    ).to(dispositivo)

    criterio = nn.BCEWithLogitsLoss()

    otimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=LEARNING_RATE,
        eps=1e-7
    )

    historico = {
        "loss": [],
        "val_loss": []
    }

    if dispositivo.type == "cuda":
        torch.cuda.synchronize()

    inicio = time.perf_counter()

    for epoca in range(epocas):

        modelo.train()

        perda_treino = 0.0

        for entradas, rotulos in loader_treino:

            entradas = entradas.to(dispositivo)
            rotulos = rotulos.to(dispositivo)

            otimizador.zero_grad()

            logits = modelo(entradas)

            perda = criterio(logits, rotulos)

            perda.backward()

            otimizador.step()

            perda_treino += (
                perda.item() * len(rotulos)
            )

        perda_treino /= len(treino)

        modelo.eval()

        perda_val = 0.0

        with torch.no_grad():

            for entradas, rotulos in loader_val:

                entradas = entradas.to(dispositivo)
                rotulos = rotulos.to(dispositivo)

                logits = modelo(entradas)

                perda = criterio(logits, rotulos)

                perda_val += (
                    perda.item() * len(rotulos)
                )

        perda_val /= len(validacao)

        historico["loss"].append(perda_treino)
        historico["val_loss"].append(perda_val)

        print(
            f"Época {epoca + 1}/{epocas} | "
            f"loss: {perda_treino:.4f} | "
            f"val_loss: {perda_val:.4f}",
            flush=True
        )

    if dispositivo.type == "cuda":
        torch.cuda.synchronize()

    tempo = time.perf_counter() - inicio

    probabilidades = []

    modelo.eval()

    with torch.no_grad():

        for entradas, _ in loader_val:

            entradas = entradas.to(dispositivo)

            probs = modelo.prever_probabilidade(entradas)

            probabilidades.extend(
                probs.cpu().numpy().tolist()
            )

    metricas = calcular_metricas(
        y_val,
        probabilidades,
        LIMIAR
    )

    entrada = torch.tensor(
        X_val[:1],
        dtype=torch.long,
        device=dispositivo
    )

    @torch.no_grad()
    def prever(x):
        return (
            modelo.prever_probabilidade(x)
            .cpu()
            .numpy()
        )

    latencia = medir_latencia(prever, entrada)

    arquivo = PASTA_MODELOS / "lstm_torch.pt"

    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "vocab_size": len(pipeline.vocab),
            "max_len": pipeline.max_len,
            "embedding_dim": 128,
            "unidades_lstm": 64,
            "dropout": 0.3
        },
        arquivo
    )

    parametros = sum(
        p.numel() for p in modelo.parameters()
    )

    return registrar(
        nome="lstm_torch",
        metricas=metricas,
        tempo=tempo,
        latencia=latencia,
        parametros=parametros,
        dispositivo=str(dispositivo),
        historico=historico,
        n_amostras=len(y_val),
        pacotes=("torch", "numpy", "scikit-learn"),
        arquivo_modelo=arquivo,
        epocas=epocas
    )
