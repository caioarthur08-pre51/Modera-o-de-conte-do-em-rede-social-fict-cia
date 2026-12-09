"""Experimentos do item 3.1 (etapa 03). Uso: `python main.py treinar --modelo bots`.

1. XOR: perceptron falha, MLP resolve (execução reproduzível).
2. Gradiente analítico × numérico (perceptron e MLP, lotes pequenos de bots).
3. Bots: perceptron + MLP com sigmoide, tanh e ReLU no MESMO protocolo
   (mesma divisão, arquitetura, esquema de inicialização, épocas, taxa e lote).
4. Desaparecimento do gradiente: norma do gradiente por camada numa MLP
   profunda, na inicialização, para cada ativação.

Tudo é avaliado na VALIDAÇÃO. O teste dos bots só entra na etapa de avaliação final.
"""

from __future__ import annotations

import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from dados.bots_sinteticos import carregar_bots
from dados.preparar import PROCESSADOS
from fundamentos.gradiente_numerico import ERRO_MAXIMO, erro_relativo_maximo
from fundamentos.mlp_numpy import MLP
from fundamentos.perceptron_numpy import Perceptron
from treino.registro import GRAFICOS, RAIZ, registrar_execucao, versoes
from treino.semente import SEMENTE_PADRAO, fixar_semente

ATIVACOES_COMPARADAS = ("sigmoide", "tanh", "relu")
# Orçamento idêntico para todas as ativações
CONFIG_BOTS = {"camadas_ocultas": (16,), "epocas": 150, "taxa": 0.1, "tamanho_lote": 64}
CONFIG_XOR = {"camadas_ocultas": (4,), "ativacao": "tanh", "epocas": 2000, "taxa": 0.5}
X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0])
SAIDA = RAIZ / "experimentos"


def _metricas(y, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "acuracia": float(np.mean(pred == y)),
        "precisao": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auc": float(roc_auc_score(y, proba)),
    }


def _escrever_csv(caminho, linhas: list[dict]) -> None:
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)


# ------------------------------------------------------------------ 1. XOR


def experimento_xor(semente: int = SEMENTE_PADRAO) -> dict:
    fixar_semente(semente)
    perceptron = Perceptron(2, semente)
    perceptron.treinar(X_XOR, Y_XOR, epocas=CONFIG_XOR["epocas"], taxa=CONFIG_XOR["taxa"])
    mlp = MLP(2, CONFIG_XOR["camadas_ocultas"], CONFIG_XOR["ativacao"], semente)
    mlp.treinar(X_XOR, Y_XOR, epocas=CONFIG_XOR["epocas"], taxa=CONFIG_XOR["taxa"], tamanho_lote=4, semente=semente)

    resultado = {
        "perceptron": float(np.mean(perceptron.prever(X_XOR) == Y_XOR)),
        "mlp": float(np.mean(mlp.prever(X_XOR) == Y_XOR)),
    }
    # fronteiras de decisão lado a lado
    grade = np.linspace(-0.5, 1.5, 200)
    gx, gy = np.meshgrid(grade, grade)
    pontos = np.column_stack([gx.ravel(), gy.ravel()])
    fig, eixos = plt.subplots(1, 2, figsize=(9, 4))
    for eixo, (nome, proba) in zip(
        eixos,
        [("Perceptron", perceptron.forward(pontos)), ("MLP 2-4-1 (tanh)", mlp.prever_proba(pontos))],
    ):
        eixo.contourf(gx, gy, proba.reshape(gx.shape), levels=20, cmap="RdBu_r", alpha=0.7)
        eixo.contour(gx, gy, proba.reshape(gx.shape), levels=[0.5], colors="k")
        eixo.scatter(X_XOR[:, 0], X_XOR[:, 1], c=Y_XOR, cmap="RdBu_r", edgecolors="k", s=120)
        acc = resultado["perceptron" if nome == "Perceptron" else "mlp"]
        eixo.set_title(f"{nome}: acurácia {acc:.0%}")
        eixo.set_xlabel("x1")
        eixo.set_ylabel("x2")
    fig.tight_layout()
    fig.savefig(GRAFICOS / "etapa03_xor_fronteiras.png", dpi=120)
    plt.close(fig)

    for nome, acc in resultado.items():
        registrar_execucao({
            "execucao": f"e03_xor_{nome}", "etapa": "03", "item": "3.1", "modelo": f"{nome}_numpy",
            "seed": semente, "particao": "xor_4_pontos", "n_amostras": 4, "dispositivo": "cpu",
            "versoes": versoes("numpy"), "acuracia": acc,
            "observacoes": f"{CONFIG_XOR['epocas']} épocas, taxa {CONFIG_XOR['taxa']}"
            + ("; MLP 2-4-1 tanh" if nome == "mlp" else "; fronteira linear"),
        })
    return resultado


# ------------------------------------------------- 2. gradiente numérico


def experimento_gradiente(semente: int = SEMENTE_PADRAO) -> list[dict]:
    dados = carregar_bots(PROCESSADOS, semente)
    X, y = dados["treino"][0][:16], dados["treino"][1][:16]
    linhas = [{"modelo": "perceptron", "ativacao": "-", "erro_relativo_max": erro_relativo_maximo(Perceptron(4, semente), X, y)}]
    for ativ in ATIVACOES_COMPARADAS:
        for camadas in [(16,), (8, 8)]:
            erro = erro_relativo_maximo(MLP(4, camadas, ativ, semente), X, y)
            linhas.append({"modelo": f"mlp{camadas}", "ativacao": ativ, "erro_relativo_max": erro})
    for l in linhas:
        l["tolerancia"] = ERRO_MAXIMO
        l["passou"] = l["erro_relativo_max"] < ERRO_MAXIMO
    _escrever_csv(SAIDA / "etapa03_gradiente_numerico.csv", linhas)
    return linhas


# ---------------------------------------------------- 3. bots × ativações


def experimento_ativacoes(semente: int = SEMENTE_PADRAO) -> dict[str, dict]:
    dados = carregar_bots(PROCESSADOS, semente)
    (Xtr, ytr), (Xva, yva) = dados["treino"], dados["validacao"]
    resultados, historicos = {}, {}

    # baseline linear: perceptron
    fixar_semente(semente)
    inicio = time.perf_counter()
    p = Perceptron(4, semente)
    p.treinar(Xtr, ytr, epocas=CONFIG_BOTS["epocas"], taxa=CONFIG_BOTS["taxa"] * 10)
    tempo = time.perf_counter() - inicio
    resultados["perceptron"] = {**_metricas(yva, p.forward(Xva)), "tempo": tempo}

    for ativ in ATIVACOES_COMPARADAS:
        fixar_semente(semente)
        mlp = MLP(4, CONFIG_BOTS["camadas_ocultas"], ativ, semente)
        inicio = time.perf_counter()
        historicos[ativ] = mlp.treinar(
            Xtr, ytr, Xva, yva, epocas=CONFIG_BOTS["epocas"], taxa=CONFIG_BOTS["taxa"],
            tamanho_lote=CONFIG_BOTS["tamanho_lote"], semente=semente,
        )
        tempo = time.perf_counter() - inicio
        resultados[ativ] = {
            **_metricas(yva, mlp.prever_proba(Xva)),
            "tempo": tempo,
            "perda_val_final": historicos[ativ][-1]["perda_val"],
            "melhor_perda_val": min(h["perda_val"] for h in historicos[ativ]),
            "epoca_90pct": next(
                (h["epoca"] for h in historicos[ativ] if h["acuracia_val"] >= 0.90), None
            ),
            "parametros": mlp.contar_parametros(),
        }

    # registros
    cfg = CONFIG_BOTS
    for nome, r in resultados.items():
        registrar_execucao({
            "execucao": f"e03_bots_{nome}", "etapa": "03", "item": "3.1",
            "modelo": "perceptron_numpy" if nome == "perceptron" else f"mlp_numpy_{nome}",
            "seed": semente, "particao": "validacao", "n_amostras": len(yva), "dispositivo": "cpu",
            "versoes": versoes("numpy"), "tempo_treino_s": r["tempo"], "acuracia": r["acuracia"],
            "precisao": r["precisao"], "recall": r["recall"], "f1_macro": r["f1_macro"], "auc": r["auc"],
            "observacoes": (
                f"{cfg['epocas']} épocas, taxa {cfg['taxa'] * 10}, lote completo" if nome == "perceptron"
                else f"4-16-1, {cfg['epocas']} épocas, taxa {cfg['taxa']}, lote {cfg['tamanho_lote']}; "
                f"perda_val_final {r['perda_val_final']:.4f}; precisão/recall da classe bot"
            ),
        })
    linhas_hist = [{"ativacao": a, **h} for a, hs in historicos.items() for h in hs]
    _escrever_csv(SAIDA / "etapa03_historico_ativacoes.csv", linhas_hist)

    # curvas
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.2))
    cores = {"sigmoide": "#1f77b4", "tanh": "#ff7f0e", "relu": "#2ca02c"}
    for ativ, hs in historicos.items():
        ep = [h["epoca"] for h in hs]
        eixos[0].plot(ep, [h["perda_treino"] for h in hs], "--", color=cores[ativ], alpha=0.6)
        eixos[0].plot(ep, [h["perda_val"] for h in hs], color=cores[ativ], label=ativ)
        eixos[1].plot(ep, [h["acuracia_treino"] for h in hs], "--", color=cores[ativ], alpha=0.6)
        eixos[1].plot(ep, [h["acuracia_val"] for h in hs], color=cores[ativ], label=ativ)
        eixos[2].plot(ep, [h["norma_grad_camada1"] for h in hs], color=cores[ativ], label=ativ)
    eixos[0].set_title("Perda (tracejado = treino, contínuo = validação)")
    eixos[1].set_title("Acurácia (tracejado = treino, contínuo = validação)")
    eixos[1].axhline(resultados["perceptron"]["acuracia"], color="gray", ls=":", label="perceptron (val)")
    eixos[2].set_title("Norma média do gradiente de W1")
    eixos[2].set_yscale("log")
    for e in eixos:
        e.set_xlabel("época")
        e.legend()
        e.grid(alpha=0.3)
    fig.suptitle("MLP 4-16-1 nos bots sintéticos — mesmo protocolo para as três ativações")
    fig.tight_layout()
    fig.savefig(GRAFICOS / "etapa03_curvas_ativacoes.png", dpi=120)
    plt.close(fig)
    return resultados


# ------------------------------------------ 4. desaparecimento do gradiente


def experimento_gradiente_profundo(semente: int = SEMENTE_PADRAO, profundidade: int = 6) -> list[dict]:
    dados = carregar_bots(PROCESSADOS, semente)
    X, y = dados["treino"]
    linhas = []
    for ativ in ATIVACOES_COMPARADAS:
        mlp = MLP(4, (16,) * profundidade, ativ, semente)
        g = mlp.gradientes(X, y)
        for k, dW in enumerate(g["W"], start=1):
            linhas.append({"ativacao": ativ, "camada": k, "norma_grad": float(np.linalg.norm(dW))})
    _escrever_csv(SAIDA / "etapa03_gradiente_por_camada.csv", linhas)

    fig, eixo = plt.subplots(figsize=(7, 4))
    for ativ in ATIVACOES_COMPARADAS:
        pts = [l for l in linhas if l["ativacao"] == ativ]
        eixo.plot([p["camada"] for p in pts], [p["norma_grad"] for p in pts], "o-", label=ativ)
    eixo.set_yscale("log")
    eixo.set_xlabel("camada (1 = mais perto da entrada)")
    eixo.set_ylabel("||dL/dW|| na inicialização")
    eixo.set_title(f"MLP com {profundidade} camadas ocultas de 16: gradiente por camada")
    eixo.grid(alpha=0.3)
    eixo.legend()
    fig.tight_layout()
    fig.savefig(GRAFICOS / "etapa03_gradiente_por_camada.png", dpi=120)
    plt.close(fig)
    return linhas


def executar_tudo(semente: int = SEMENTE_PADRAO) -> dict:
    GRAFICOS.mkdir(parents=True, exist_ok=True)
    print("1/4 XOR...")
    xor = experimento_xor(semente)
    print(f"    perceptron {xor['perceptron']:.0%} | MLP {xor['mlp']:.0%}")
    print("2/4 gradiente numérico...")
    grad = experimento_gradiente(semente)
    print(f"    pior erro relativo {max(l['erro_relativo_max'] for l in grad):.2e} (tolerância {ERRO_MAXIMO:g})")
    print("3/4 ativações nos bots...")
    ativ = experimento_ativacoes(semente)
    for nome, r in ativ.items():
        print(f"    {nome:10s} acc {r['acuracia']:.4f}  f1_macro {r['f1_macro']:.4f}  auc {r['auc']:.4f}  {r['tempo']:.1f}s")
    print("4/4 gradiente por camada...")
    profundo = experimento_gradiente_profundo(semente)
    print("Gráficos em experimentos/graficos/ e linhas em experimentos/resultados.csv")
    return {"xor": xor, "gradiente": grad, "ativacoes": ativ, "profundo": profundo}
