"""Etapa 03: ativações, forward, gradiente (numérico), XOR e casos de borda."""

import ast
from pathlib import Path

import numpy as np
import pytest

from fundamentos import ativacoes
from fundamentos.gradiente_numerico import ERRO_MAXIMO, erro_relativo_maximo
from fundamentos.mlp_numpy import MLP
from fundamentos.perceptron_numpy import Perceptron

X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0])


@pytest.mark.parametrize("nome", sorted(ativacoes.ATIVACOES))
def test_derivadas_batem_com_diferenca_finita(nome):
    f, df = ativacoes.obter_ativacao(nome)
    z = np.array([-3.0, -0.7, 0.4, 2.5])  # longe de z = 0 (dobra da ReLU)
    eps = 1e-6
    numerica = (f(z + eps) - f(z - eps)) / (2 * eps)
    assert np.allclose(df(z), numerica, atol=1e-6)


def test_sigmoide_estavel_e_saturada():
    s = ativacoes.sigmoide(np.array([-1000.0, 0.0, 1000.0]))
    assert np.allclose(s, [0.0, 0.5, 1.0]) and np.all(np.isfinite(s))
    assert ativacoes.derivada_sigmoide(np.array([0.0]))[0] == pytest.approx(0.25)
    assert ativacoes.derivada_sigmoide(np.array([10.0]))[0] < 1e-4  # saturação


def test_ativacao_desconhecida():
    with pytest.raises(ValueError):
        ativacoes.obter_ativacao("softplus")


def test_forward_formas():
    X = np.random.default_rng(0).normal(size=(5, 4))
    assert Perceptron(4).forward(X).shape == (5,)
    p, cache = MLP(4, (8,), "relu").forward(X)
    assert p.shape == (5, 1)
    assert cache["Z"][0].shape == (5, 8) and cache["A"][1].shape == (5, 8)
    assert np.all((p > 0) & (p < 1))
    assert MLP(4, (8,)).forward(X[:1])[0].shape == (1, 1)  # lote de tamanho 1


def test_gradiente_perceptron():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(10, 4)), rng.integers(0, 2, 10)
    assert erro_relativo_maximo(Perceptron(4), X, y) < ERRO_MAXIMO


@pytest.mark.parametrize("ativacao", ["sigmoide", "tanh", "relu", "leaky_relu"])
@pytest.mark.parametrize("camadas", [(6,), (5, 4)])
def test_gradiente_mlp(ativacao, camadas):
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(10, 4)), rng.integers(0, 2, 10)
    modelo = MLP(4, camadas, ativacao)
    # ReLU não é derivável em z = 0. Se um neurônio recebe só zeros, z = b = 0
    # exatamente e a diferença finita mede a "dobra" (inclinação 0,5), não um
    # erro do backprop. Vieses de 0,1 tiram os pontos da dobra.
    for b in modelo.b:
        b += 0.1
    assert erro_relativo_maximo(modelo, X, y) < ERRO_MAXIMO


def test_gradiente_com_classe_ausente_no_lote():
    X = np.random.default_rng(3).normal(size=(6, 4))
    assert erro_relativo_maximo(MLP(4, (5,), "tanh"), X, np.zeros(6)) < ERRO_MAXIMO


def test_xor_perceptron_falha_mlp_resolve():
    p = Perceptron(2)
    p.treinar(X_XOR, Y_XOR, epocas=2000, taxa=0.5)
    assert np.mean(p.prever(X_XOR) == Y_XOR) <= 0.75  # nenhuma reta acerta os 4
    m = MLP(2, (4,), "tanh")
    m.treinar(X_XOR, Y_XOR, epocas=2000, taxa=0.5, tamanho_lote=4)
    assert np.mean(m.prever(X_XOR) == Y_XOR) == 1.0


def test_treino_reprodutivel():
    a, b = MLP(2, (4,), "relu", semente=7), MLP(2, (4,), "relu", semente=7)
    ha = a.treinar(X_XOR, Y_XOR, epocas=50, taxa=0.3, tamanho_lote=2, semente=7)
    hb = b.treinar(X_XOR, Y_XOR, epocas=50, taxa=0.3, tamanho_lote=2, semente=7)
    assert ha == hb


@pytest.mark.parametrize("modelo", [Perceptron(4), MLP(4, (3,))])
def test_entrada_vazia_e_dimensao_errada(modelo):
    with pytest.raises(ValueError, match="vazia"):
        modelo.forward(np.empty((0, 4)))
    with pytest.raises(ValueError, match="atributos"):
        modelo.forward(np.ones((2, 3)))
    with pytest.raises(ValueError):
        modelo.forward(np.ones(4))  # vetor 1D
    with pytest.raises(ValueError):
        modelo.gradientes(np.ones((3, 4)), np.ones(2))  # y de tamanho errado


def test_camadas_invalidas():
    with pytest.raises(ValueError):
        MLP(4, ())


def test_fundamentos_nao_usam_frameworks():
    proibidos = {"tensorflow", "torch", "sklearn", "keras"}
    for arquivo in Path("fundamentos").glob("*.py"):
        for no in ast.walk(ast.parse(arquivo.read_text(encoding="utf-8"))):
            if isinstance(no, ast.Import):
                nomes = [a.name.split(".")[0] for a in no.names]
            elif isinstance(no, ast.ImportFrom):
                nomes = [(no.module or "").split(".")[0]]
            else:
                continue
            assert not proibidos & set(nomes), f"{arquivo} importa {nomes}"
