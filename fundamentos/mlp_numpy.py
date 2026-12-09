"""MLP com retropropagação do zero, somente NumPy.

Arquitetura padrão (uma camada oculta), para n amostras e d atributos:

    X  (n, d)
    Z1 = X·W1 + b1        W1 (d, h)   b1 (h,)   Z1 (n, h)
    A1 = g(Z1)            g = sigmoide | tanh | relu | leaky_relu
    Z2 = A1·W2 + b2       W2 (h, 1)   b2 (1,)   Z2 (n, 1)
    P  = sigmoide(Z2)     probabilidade da classe 1, (n, 1)
    L  = entropia cruzada binária média

Retropropagação (regra da cadeia, de trás para frente):

    dZ2 = (P - Y) / n                     (n, 1)  sigmoide + entropia cruzada
    dW2 = A1ᵀ · dZ2                       (h, 1)
    db2 = soma das linhas de dZ2          (1,)
    dA1 = dZ2 · W2ᵀ                       (n, h)
    dZ1 = dA1 * g'(Z1)                    (n, h)  <- gradiente da camada oculta
    dW1 = Xᵀ · dZ1                        (d, h)
    db1 = soma das linhas de dZ1          (h,)

O termo g'(Z1) é onde a ativação influencia o aprendizado: com sigmoide ele
vale no máximo 0,25, então o sinal que chega a W1 é sempre reduzido.

`camadas_ocultas` aceita mais de uma camada (ex.: (16, 16, 16, 16)); o laço
de `backward` repete exatamente as linhas dA -> dZ -> dW, db acima para cada
camada. Isso é usado só no experimento de desaparecimento do gradiente.
"""

from __future__ import annotations

import numpy as np

from fundamentos.ativacoes import obter_ativacao, sigmoide
from fundamentos.perceptron_numpy import entropia_cruzada, validar_entrada


class MLP:
    def __init__(
        self,
        n_atributos: int,
        camadas_ocultas: tuple[int, ...] = (16,),
        ativacao: str = "relu",
        semente: int = 42,
    ):
        if not camadas_ocultas or min(camadas_ocultas) <= 0:
            raise ValueError("camadas_ocultas precisa de ao menos uma camada com tamanho > 0")
        self.n_atributos = n_atributos
        self.nome_ativacao = ativacao
        self.g, self.dg = obter_ativacao(ativacao)
        rng = np.random.default_rng(semente)
        tamanhos = [n_atributos, *camadas_ocultas, 1]
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for i, (entrada, saida) in enumerate(zip(tamanhos[:-1], tamanhos[1:])):
            # He para ReLU/Leaky ReLU, Xavier (Glorot) para sigmoide/tanh e para a saída.
            oculta_relu = i < len(tamanhos) - 2 and ativacao in ("relu", "leaky_relu")
            escala = np.sqrt(2.0 / entrada) if oculta_relu else np.sqrt(1.0 / entrada)
            self.W.append(rng.normal(0.0, escala, (entrada, saida)))
            self.b.append(np.zeros(saida))

    # ------------------------------------------------------------ forward
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict]:
        """Devolve P (n, 1) e o cache com Z e A de cada camada."""
        X = validar_entrada(X, self.n_atributos)
        A = [X]  # A[0] = entrada
        Z = []
        for k in range(len(self.W)):
            z = A[-1] @ self.W[k] + self.b[k]
            Z.append(z)
            ultima = k == len(self.W) - 1
            A.append(sigmoide(z) if ultima else self.g(z))
        return A[-1], {"A": A, "Z": Z}

    def prever_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0].ravel()

    def prever(self, X: np.ndarray, limiar: float = 0.5) -> np.ndarray:
        return (self.prever_proba(X) >= limiar).astype(int)

    def perda(self, X: np.ndarray, y: np.ndarray) -> float:
        return entropia_cruzada(self.prever_proba(X), np.asarray(y, dtype=float))

    # ----------------------------------------------------------- backward
    def backward(self, cache: dict, y: np.ndarray) -> dict[str, list[np.ndarray]]:
        A, Z = cache["A"], cache["Z"]
        n = A[0].shape[0]
        Y = np.asarray(y, dtype=float).reshape(-1, 1)
        if Y.shape[0] != n:
            raise ValueError("X e y têm números diferentes de amostras")
        dW = [np.empty(0)] * len(self.W)
        db = [np.empty(0)] * len(self.W)

        dZ = (A[-1] - Y) / n  # camada de saída: sigmoide + entropia cruzada
        for k in reversed(range(len(self.W))):
            dW[k] = A[k].T @ dZ
            db[k] = dZ.sum(axis=0)
            if k > 0:
                dA = dZ @ self.W[k].T          # volta para a camada anterior
                dZ = dA * self.dg(Z[k - 1])    # gradiente da camada oculta
        return {"W": dW, "b": db}

    def gradientes(self, X: np.ndarray, y: np.ndarray) -> dict[str, list[np.ndarray]]:
        validar_entrada(X, self.n_atributos, y)
        _, cache = self.forward(X)
        return self.backward(cache, y)

    # ------------------------------------------------------- atualização
    def passo(self, grads: dict[str, list[np.ndarray]], taxa: float) -> None:
        for k in range(len(self.W)):
            self.W[k] -= taxa * grads["W"][k]
            self.b[k] -= taxa * grads["b"][k]

    def treinar(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epocas: int = 100,
        taxa: float = 0.1,
        tamanho_lote: int = 64,
        semente: int = 42,
    ) -> list[dict]:
        """Gradiente descendente em minilotes. Registra perda/acurácia por época
        e a norma média do gradiente da PRIMEIRA camada (diagnóstico)."""
        X = validar_entrada(X, self.n_atributos, y)
        y = np.asarray(y)
        rng = np.random.default_rng(semente)
        historico = []
        for epoca in range(1, epocas + 1):
            ordem = rng.permutation(len(X))
            normas = []
            for inicio in range(0, len(X), tamanho_lote):
                idx = ordem[inicio : inicio + tamanho_lote]
                grads = self.gradientes(X[idx], y[idx])
                normas.append(np.linalg.norm(grads["W"][0]))
                self.passo(grads, taxa)
            linha = {
                "epoca": epoca,
                "perda_treino": self.perda(X, y),
                "acuracia_treino": float(np.mean(self.prever(X) == y)),
                "norma_grad_camada1": float(np.mean(normas)),
            }
            if X_val is not None:
                linha["perda_val"] = self.perda(X_val, y_val)
                linha["acuracia_val"] = float(np.mean(self.prever(X_val) == y_val))
            historico.append(linha)
        return historico

    # ---------------------------------------- acesso para gradiente numérico
    def parametros(self) -> dict[str, np.ndarray]:
        p = {}
        for k in range(len(self.W)):
            p[f"W{k + 1}"] = self.W[k]
            p[f"b{k + 1}"] = self.b[k]
        return p

    def definir_parametro(self, nome: str, valor: np.ndarray) -> None:
        k = int(nome[1:]) - 1
        (self.W if nome[0] == "W" else self.b)[k] = valor

    def gradientes_por_nome(self, X, y) -> dict[str, np.ndarray]:
        g = self.gradientes(X, y)
        saida = {}
        for k in range(len(self.W)):
            saida[f"W{k + 1}"] = g["W"][k]
            saida[f"b{k + 1}"] = g["b"][k]
        return saida

    def contar_parametros(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))
