"""Funções de ativação e derivadas, somente NumPy.

Todas as derivadas recebem a PRÉ-ATIVAÇÃO z (z = x·W + b), e não a saída.

Saturação e desaparecimento do gradiente
----------------------------------------
- sigmoide: s(z) = 1 / (1 + e^-z), s'(z) = s(z)(1 - s(z)). O máximo de s'
  é 0,25 (em z = 0); para |z| > 5 fica < 0,007. Na retropropagação o
  gradiente é multiplicado por s'(z) em cada camada, então com k camadas
  ele encolhe pelo menos 0,25^k: o gradiente "desaparece".
- tanh: t'(z) = 1 - tanh(z)^2. Máximo 1 (em z = 0) e saída centrada em zero,
  mas também satura quando |z| é grande.
- ReLU: max(0, z), derivada 1 para z > 0. Não satura no lado positivo,
  então o gradiente passa inteiro; o risco é o neurônio "morto" (z < 0
  sempre => derivada 0).
- Leaky ReLU: inclinação pequena (0,01) para z < 0, evitando neurônio morto.
"""

from __future__ import annotations

import numpy as np


def sigmoide(z: np.ndarray) -> np.ndarray:
    # forma estável: evita overflow de exp para z muito negativo
    z = np.asarray(z, dtype=float)
    saida = np.empty_like(z)
    pos = z >= 0
    saida[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    saida[~pos] = e / (1.0 + e)
    return saida


def derivada_sigmoide(z: np.ndarray) -> np.ndarray:
    s = sigmoide(z)
    return s * (1.0 - s)


def tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def derivada_tanh(z: np.ndarray) -> np.ndarray:
    return 1.0 - np.tanh(z) ** 2


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def derivada_relu(z: np.ndarray) -> np.ndarray:
    # em z = 0 a derivada não existe; por convenção usamos 0
    return (np.asarray(z) > 0).astype(float)


def leaky_relu(z: np.ndarray, alfa: float = 0.01) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, z, alfa * z)


def derivada_leaky_relu(z: np.ndarray, alfa: float = 0.01) -> np.ndarray:
    return np.where(np.asarray(z) > 0, 1.0, alfa)


# nome -> (função, derivada)
ATIVACOES = {
    "sigmoide": (sigmoide, derivada_sigmoide),
    "tanh": (tanh, derivada_tanh),
    "relu": (relu, derivada_relu),
    "leaky_relu": (leaky_relu, derivada_leaky_relu),
}


def obter_ativacao(nome: str):
    if nome not in ATIVACOES:
        raise ValueError(f"Ativação desconhecida: {nome}. Opções: {sorted(ATIVACOES)}")
    return ATIVACOES[nome]
