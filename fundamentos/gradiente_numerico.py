"""Verificação do gradiente analítico por diferenças finitas centrais.

Para cada parâmetro θ_i:   (L(θ_i + ε) - L(θ_i - ε)) / (2ε)

Erro relativo, por tensor de parâmetros (W1, b1, ...):
    ||analítico - numérico|| / max(||analítico|| + ||numérico||, 1e-12)
Medimos pela norma do tensor inteiro, e não elemento a elemento, porque um
neurônio ReLU inativo tem gradiente 0 exato e o numérico dá ~1e-11; a razão
elemento a elemento explodiria sem haver erro real.
Com float64 e ε = 1e-5, a tolerância documentada é ERRO_MAXIMO = 1e-6.
"""

from __future__ import annotations

import numpy as np

EPSILON = 1e-5
ERRO_MAXIMO = 1e-6


def gradiente_numerico(modelo, X, y, epsilon: float = EPSILON) -> dict[str, np.ndarray]:
    saida = {}
    for nome, valor in modelo.parametros().items():
        original = np.array(valor, dtype=float, copy=True)
        grad = np.zeros_like(original)
        for i in np.ndindex(original.shape):
            mais, menos = original.copy(), original.copy()
            mais[i] += epsilon
            menos[i] -= epsilon
            modelo.definir_parametro(nome, mais)
            l_mais = modelo.perda(X, y)
            modelo.definir_parametro(nome, menos)
            l_menos = modelo.perda(X, y)
            grad[i] = (l_mais - l_menos) / (2 * epsilon)
        modelo.definir_parametro(nome, original)
        saida[nome] = grad
    return saida


def gradiente_analitico(modelo, X, y) -> dict[str, np.ndarray]:
    if hasattr(modelo, "gradientes_por_nome"):
        return modelo.gradientes_por_nome(X, y)
    return modelo.gradientes(X, y)


def erro_relativo_maximo(modelo, X, y) -> float:
    analitico = gradiente_analitico(modelo, X, y)
    numerico = gradiente_numerico(modelo, X, y)
    pior = 0.0
    for nome, g_num in numerico.items():
        g_ana = np.asarray(analitico[nome], dtype=float).reshape(g_num.shape)
        erro = np.linalg.norm(g_ana - g_num) / max(
            np.linalg.norm(g_ana) + np.linalg.norm(g_num), 1e-12
        )
        pior = max(pior, float(erro))
    return pior
