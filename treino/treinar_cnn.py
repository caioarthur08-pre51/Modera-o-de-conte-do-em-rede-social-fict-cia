"""Experimentos do item 3.2 (etapa 04). Uso: `python main.py treinar --modelo cnn`.

Protocolo idêntico para as comparações: mesmas divisões (dados/divisoes),
resolução 32×32, otimizador Adam (taxa 1e-3), lote 128, no máximo
`EPOCAS` épocas com parada antecipada (val_loss, paciência 3, restaura os
melhores pesos), pesos de classe calculados só no treino e semente 42.

Execuções:
    cnn_sem_aumento   CNN, treino sem aumento de dados
    mlp_sem_aumento   MLP com pixels achatados, mesmo protocolo  -> CNN × MLP
    cnn_com_aumento   CNN com recorte + ruído + JPEG só no treino -> efeito do aumento

O modelo salvo é a melhor CNN na VALIDAÇÃO (F1 macro). O teste não é usado aqui.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from dados.imagens_cifar10 import ROTULOS_BINARIOS, carregar_divisoes
from dados.preparar import BRUTOS, DIVISOES
from modelos import cnn_tf
from treino.registro import GRAFICOS, RAIZ, registrar_execucao, versoes
from treino.semente import SEMENTE_PADRAO, fixar_semente

EPOCAS = 20
LOTE = 128
TAXA = 1e-3
PACIENCIA = 3
SAIDA = RAIZ / "experimentos"
PASTA_DEMO = RAIZ / "dados" / "amostras" / "imagens"


def pesos_de_classe(y: np.ndarray) -> dict[int, float]:
    """Compensa 70% fora_da_politica × 30% permitida (calculado no treino)."""
    contagem = np.bincount(y, minlength=2)
    if np.any(contagem == 0):
        raise ValueError("O treino precisa ter as duas classes")
    return {c: float(len(y) / (2 * contagem[c])) for c in (0, 1)}


def metricas(y: np.ndarray, proba: np.ndarray, limiar: float = 0.5) -> dict:
    pred = (proba >= limiar).astype(int)
    return {
        "acuracia": float(np.mean(pred == y)),
        "precisao": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auc": float(roc_auc_score(y, proba)) if len(np.unique(y)) == 2 else float("nan"),
    }


def treinar(nome: str, modelo: tf.keras.Model, dados: dict, aumento: bool, epocas: int, semente: int) -> dict:
    fixar_semente(semente)
    (xtr, ytr), (xva, yva) = dados["treino"], dados["validacao"]
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(TAXA),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    parada = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)
    inicio = time.perf_counter()
    hist = modelo.fit(
        cnn_tf.criar_dataset(xtr, ytr, LOTE, treino=True, aumento=aumento, semente=semente),
        validation_data=cnn_tf.criar_dataset(xva, yva, LOTE, treino=False),
        epochs=epocas,
        class_weight=pesos_de_classe(ytr),
        callbacks=[parada],
        verbose=2,
    )
    tempo = time.perf_counter() - inicio
    inicio = time.perf_counter()
    proba = cnn_tf.prever_lote(modelo, xva)
    latencia_ms = (time.perf_counter() - inicio) / len(xva) * 1000
    return {
        "nome": nome,
        "modelo": modelo,
        "historico": hist.history,
        "tempo": tempo,
        "latencia_ms": latencia_ms,
        "parametros": modelo.count_params(),
        "epocas_rodadas": len(hist.history["loss"]),
        "aumento": aumento,
        **metricas(yva, proba),
    }


# ------------------------------------------------------------------ gráficos


def grafico_curvas(resultados: list[dict]) -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.2))
    for r in resultados:
        h = r["historico"]
        ep = np.arange(1, len(h["loss"]) + 1)
        linha = eixos[0].plot(ep, h["val_loss"], label=r["nome"])[0]
        eixos[0].plot(ep, h["loss"], "--", color=linha.get_color(), alpha=0.5)
        eixos[1].plot(ep, h["val_accuracy"], label=r["nome"], color=linha.get_color())
        eixos[1].plot(ep, h["accuracy"], "--", color=linha.get_color(), alpha=0.5)
    eixos[0].set_title("Perda (tracejado = treino, contínuo = validação)")
    eixos[1].set_title("Acurácia (tracejado = treino, contínuo = validação)")
    for e in eixos:
        e.set_xlabel("época")
        e.grid(alpha=0.3)
        e.legend()
    fig.tight_layout()
    fig.savefig(GRAFICOS / "etapa04_curvas_cnn_mlp.png", dpi=120)
    plt.close(fig)


def grafico_aumento(x: np.ndarray, semente: int) -> None:
    fig, eixos = plt.subplots(2, 5, figsize=(11, 4.6))
    for linha, img in enumerate(x[:2]):
        eixos[linha, 0].imshow(img)
        eixos[linha, 0].set_title("original")
        for j in range(1, 5):
            aum = cnn_tf.aumentar(tf.constant(img), tf.constant([semente, linha * 10 + j], dtype=tf.int64))
            eixos[linha, j].imshow(aum.numpy().astype("uint8"))
            eixos[linha, j].set_title(f"aumentada {j}")
    for e in eixos.ravel():
        e.axis("off")
    a = cnn_tf.AUMENTO
    fig.suptitle(
        f"Aumento só no treino: recorte (borda {a['recorte_preenchimento_px']} px), "
        f"ruído σ={a['ruido_desvio']:g}, JPEG q={a['jpeg_qualidade_min']}–{a['jpeg_qualidade_max']}"
    )
    fig.tight_layout()
    fig.savefig(GRAFICOS / "etapa04_aumento_exemplos.png", dpi=120)
    plt.close(fig)


def grafico_filtros_e_mapas(modelo: tf.keras.Model, x: np.ndarray, y: np.ndarray) -> None:
    # filtros 3×3×3 da conv1, normalizados para 0..1 e exibidos como RGB
    pesos = modelo.get_layer("conv1").get_weights()[0]  # (3, 3, 3, 32)
    fig, eixos = plt.subplots(4, 8, figsize=(8, 4.4))
    for i, e in enumerate(eixos.ravel()):
        f = pesos[..., i]
        e.imshow((f - f.min()) / (f.max() - f.min() + 1e-8), interpolation="nearest")
        e.axis("off")
    fig.suptitle("Filtros 3×3 da primeira convolução (conv1, 32 filtros)")
    fig.tight_layout()
    fig.savefig(GRAFICOS / "etapa04_filtros_conv1.png", dpi=120)
    plt.close(fig)

    # mapas de características da conv1 para uma imagem de cada classe
    extrator = tf.keras.Model(modelo.inputs[0], modelo.get_layer("conv1").output)
    escolhidas = [int(np.flatnonzero(y == c)[0]) for c in (1, 0)]
    fig, eixos = plt.subplots(2, 9, figsize=(14, 3.6))
    for linha, idx in enumerate(escolhidas):
        mapas = extrator(x[idx : idx + 1].astype("float32"), training=False).numpy()[0]
        eixos[linha, 0].imshow(x[idx])
        eixos[linha, 0].set_title(f"entrada\n({ROTULOS_BINARIOS[y[idx]]})", fontsize=8)
        for j in range(8):
            eixos[linha, j + 1].imshow(mapas[..., j], cmap="viridis")
            eixos[linha, j + 1].set_title(f"mapa {j}", fontsize=8)
    for e in eixos.ravel():
        e.axis("off")
    fig.suptitle("Mapas de características da conv1 (8 de 32), imagens da validação")
    fig.tight_layout()
    fig.savefig(GRAFICOS / "etapa04_mapas_conv1.png", dpi=120)
    plt.close(fig)


# -------------------------------------------------- exemplos fora do CIFAR


def avaliar_exemplos_demo(modelo: tf.keras.Model, xva: np.ndarray, pasta: Path = PASTA_DEMO) -> dict | None:
    """Confiança em fotos novas (fora da distribuição) × validação do CIFAR-10."""
    arquivos = sorted(p for p in pasta.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not arquivos:
        return None
    linhas = []
    for arq in arquivos:
        p = float(cnn_tf.prever_lote(modelo, cnn_tf.carregar_imagem(arq))[0])
        linhas.append({"arquivo": arq.name, "prob_permitida": round(p, 4),
                       "classe": ROTULOS_BINARIOS[int(p >= 0.5)], "confianca": round(max(p, 1 - p), 4)})
    with open(SAIDA / "etapa04_exemplos_demo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)
    pv = cnn_tf.prever_lote(modelo, xva)
    return {
        "confianca_media_demo": float(np.mean([l["confianca"] for l in linhas])),
        "confianca_media_validacao": float(np.mean(np.maximum(pv, 1 - pv))),
        "n_demo": len(linhas),
    }


# ------------------------------------------------------------------- tudo


def escrever_tabela(resultados: list[dict], ood: dict | None, epocas: int = EPOCAS) -> None:
    linhas = [
        "# Etapa 04 — CNN × MLP (validação)",
        "",
        f"Protocolo: Adam {TAXA:g}, lote {LOTE}, até {epocas} épocas, parada antecipada (paciência {PACIENCIA}), pesos de classe, semente {SEMENTE_PADRAO}.",
        "",
        "| Execução | Parâmetros | Épocas | Tempo treino (s) | Latência (ms/img) | Acurácia | Precisão (permitida) | Recall (permitida) | F1 macro | AUC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in resultados:
        linhas.append(
            f"| {r['nome']} | {r['parametros']:,} | {r['epocas_rodadas']} | {r['tempo']:.1f} | {r['latencia_ms']:.3f} "
            f"| {r['acuracia']:.4f} | {r['precisao']:.4f} | {r['recall']:.4f} | {r['f1_macro']:.4f} | {r['auc']:.4f} |"
        )
    if ood:
        linhas += ["", f"Exemplos novos ({ood['n_demo']} fotos em `dados/amostras/imagens/`): confiança média "
                   f"{ood['confianca_media_demo']:.3f} × {ood['confianca_media_validacao']:.3f} na validação. "
                   "Detalhe em `experimentos/etapa04_exemplos_demo.csv`."]
    (SAIDA / "etapa04_cnn_mlp.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def executar_tudo(semente: int = SEMENTE_PADRAO, epocas: int = EPOCAS, dados: dict | None = None,
                  salvar: bool = True, registrar: bool = True) -> list[dict]:
    GRAFICOS.mkdir(parents=True, exist_ok=True)
    dados = dados or carregar_divisoes(BRUTOS, DIVISOES)
    xva, yva = dados["validacao"]
    dispositivo = "gpu" if tf.config.list_physical_devices("GPU") else "cpu"

    resultados = []
    for nome, construtor, aumento in (
        ("cnn_sem_aumento", cnn_tf.construir_cnn, False),
        ("mlp_sem_aumento", cnn_tf.construir_mlp_imagens, False),
        ("cnn_com_aumento", cnn_tf.construir_cnn, True),
    ):
        print(f"\n== {nome} ==")
        fixar_semente(semente)
        resultados.append(treinar(nome, construtor(), dados, aumento, epocas, semente))
        r = resultados[-1]
        print(f"   acc {r['acuracia']:.4f} f1_macro {r['f1_macro']:.4f} auc {r['auc']:.4f} {r['tempo']:.1f}s")
        if registrar:
            registrar_execucao({
                "execucao": f"e04_{nome}", "etapa": "04", "item": "3.2", "modelo": nome.rsplit("_", 2)[0] + "_tf",
                "seed": semente, "particao": "validacao", "n_amostras": len(yva), "dispositivo": dispositivo,
                "versoes": versoes("tensorflow", "numpy"), "tempo_treino_s": r["tempo"],
                "latencia_ms": r["latencia_ms"], "acuracia": r["acuracia"], "precisao": r["precisao"],
                "recall": r["recall"], "f1_macro": r["f1_macro"], "auc": r["auc"],
                "observacoes": f"{r['parametros']} parâmetros; {r['epocas_rodadas']} épocas; "
                f"aumento={'sim' if aumento else 'não'}; precisão/recall da classe permitida",
            })

    melhor = max((r for r in resultados if r["nome"].startswith("cnn")), key=lambda r: r["f1_macro"])
    grafico_curvas(resultados)
    grafico_aumento(dados["treino"][0], semente)
    grafico_filtros_e_mapas(melhor["modelo"], xva, yva)
    ood = avaliar_exemplos_demo(melhor["modelo"], xva)
    escrever_tabela(resultados, ood, epocas)
    if salvar:
        cnn_tf.salvar_modelo(melhor["modelo"], {
            "execucao": f"e04_{melhor['nome']}", "semente": semente, "f1_macro_validacao": melhor["f1_macro"],
            "regenerar": "python main.py treinar --modelo cnn",
        })
    print(f"\nMelhor CNN na validação: {melhor['nome']} (F1 macro {melhor['f1_macro']:.4f})")
    return resultados
