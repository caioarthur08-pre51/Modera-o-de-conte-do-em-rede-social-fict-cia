"""Perceptron (um único neurônio) do zero, somente NumPy.

Modelo:   z = X·w + b          X: (n, d)   w: (d,)   b: escalar   z: (n,)
          p = sigmoide(z)      probabilidade da classe 1
Predição: classe 1 se p >= 0,5  (equivale a z >= 0)
Perda:    entropia cruzada binária  L = -média[y log p + (1-y) log(1-p)]

Usamos a sigmoide na saída para ter uma perda derivável e treinar por
gradiente descendente (a "regra do perceptron" clássica é o caso limite).
A fronteira de decisão continua sendo a reta/hiperplano z = 0, por isso
o perceptron NÃO resolve problemas não linearmente separáveis como o XOR.

Gradiente (derivação em fundamentos/README.md):
    dL/dz = (p - y) / n
    dL/dw = Xᵀ · dL/dz        (d,)
    dL/db = soma(dL/dz)
"""

from __future__ import annotations

import numpy as np

from fundamentos.ativacoes import sigmoide

EPS = 1e-12


def validar_entrada(X: np.ndarray, n_atributos: int, y: np.ndarray | None = None) -> np.ndarray:
    """Confere forma e tamanho; usado pelo perceptron e pela MLP."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X deve ser 2D (n, d); recebido shape {X.shape}")
    if X.shape[0] == 0:
        raise ValueError("Entrada vazia: X não tem amostras")
    if X.shape[1] != n_atributos:
        raise ValueError(f"Número errado de atributos: esperado {n_atributos}, recebido {X.shape[1]}")
    if y is not None and len(np.asarray(y)) != X.shape[0]:
        raise ValueError("X e y têm números diferentes de amostras")
    return X


def entropia_cruzada(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Perceptron:
    def __init__(self, n_atributos: int, semente: int = 42):
        rng = np.random.default_rng(semente)
        self.n_atributos = n_atributos
        self.w = rng.normal(0.0, 0.1, n_atributos)
        self.b = 0.0

    # ---- propagação direta
    def forward(self, X: np.ndarray) -> np.ndarray:
        X = validar_entrada(X, self.n_atributos)
        return sigmoide(X @ self.w + self.b)

    def prever(self, X: np.ndarray) -> np.ndarray:
        return (self.forward(X) >= 0.5).astype(int)

    def perda(self, X: np.ndarray, y: np.ndarray) -> float:
        return entropia_cruzada(self.forward(X), np.asarray(y, dtype=float))

    # ---- gradiente analítico
    def gradientes(self, X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        X = validar_entrada(X, self.n_atributos, y)
        y = np.asarray(y, dtype=float)
        p = sigmoide(X @ self.w + self.b)
        dz = (p - y) / len(y)  # (n,)
        return {"w": X.T @ dz, "b": np.array(dz.sum())}

    # ---- atualização por gradiente descendente
    def passo(self, grads: dict[str, np.ndarray], taxa: float) -> None:
        self.w -= taxa * grads["w"]
        self.b -= taxa * float(grads["b"])

    def treinar(self, X, y, epocas: int = 1000, taxa: float = 0.5) -> list[dict]:
        historico = []
        for epoca in range(1, epocas + 1):
            self.passo(self.gradientes(X, y), taxa)
            historico.append(
                {"epoca": epoca, "perda": self.perda(X, y), "acuracia": float(np.mean(self.prever(X) == y))}
            )
        return historico

    # ---- acesso genérico aos parâmetros (para o gradiente numérico)
    def parametros(self) -> dict[str, np.ndarray]:
        return {"w": self.w, "b": np.array(self.b)}

    def definir_parametro(self, nome: str, valor: np.ndarray) -> None:
        if nome == "b":
            self.b = float(valor)
        else:
            self.w = valor
