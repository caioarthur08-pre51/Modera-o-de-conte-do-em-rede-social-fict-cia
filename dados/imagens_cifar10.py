"""CIFAR-10: obtenção, mapeamento para a política fictícia e divisão.

- O teste OFICIAL (10 000 imagens) é preservado como teste.
- A validação sai apenas do treino original (5 000 imagens, estratificada
  pelas 10 classes originais, semente fixa).
- gato, cão e ave = "permitida"; demais classes = "fora_da_politica".
  É uma regra fictícia de plataforma: nenhuma classe representa dano real.

As imagens não entram no Git; só os índices da validação.
"""

from __future__ import annotations

import hashlib
import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dominio.politica import CLASSES_CIFAR10, rotulo_da_imagem

URL_CIFAR10 = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5_CIFAR10 = "c58f30108f718f92721af3b95e74349a"  # publicado na página dos autores
TAMANHO_VALIDACAO = 5000
ROTULOS_BINARIOS = ("fora_da_politica", "permitida")  # índice 0 e 1


def md5_arquivo(caminho: Path) -> str:
    h = hashlib.md5()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def obter_cifar10(pasta_brutos: Path) -> Path:
    """Baixa o pacote Python oficial (se necessário), confere o MD5 e extrai."""
    pasta_brutos.mkdir(parents=True, exist_ok=True)
    pacote = pasta_brutos / "cifar-10-python.tar.gz"
    pasta = pasta_brutos / "cifar-10-batches-py"
    if not pacote.exists() and not pasta.exists():
        print("Baixando CIFAR-10 (~163 MB)...")
        urllib.request.urlretrieve(URL_CIFAR10, pacote)
    if pacote.exists():
        if md5_arquivo(pacote) != MD5_CIFAR10:
            raise RuntimeError("MD5 do CIFAR-10 diferente do publicado pelos autores.")
        if not pasta.exists():
            with tarfile.open(pacote) as tar:
                tar.extractall(pasta_brutos, filter="data")
    return pasta


def _ler_lote(arquivo: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(arquivo, "rb") as f:
        lote = pickle.load(f, encoding="bytes")
    x = lote[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NHWC, uint8
    return x, np.array(lote[b"labels"], dtype=np.int64)


def carregar_cifar10(pasta: Path) -> dict[str, np.ndarray]:
    """Treino original (50 000) e teste oficial (10 000), com classes 0..9."""
    partes = [_ler_lote(pasta / f"data_batch_{i}") for i in range(1, 6)]
    x_teste, y_teste = _ler_lote(pasta / "test_batch")
    return {
        "x_treino_original": np.concatenate([p[0] for p in partes]),
        "y_treino_original": np.concatenate([p[1] for p in partes]),
        "x_teste": x_teste,
        "y_teste": y_teste,
    }


def para_binario(classes: np.ndarray) -> np.ndarray:
    """Classe CIFAR (0..9) -> 1 permitida / 0 fora_da_politica, via dominio/politica.py."""
    tabela = np.array(
        [1 if rotulo_da_imagem(nome) == "permitida" else 0 for nome in CLASSES_CIFAR10]
    )
    classes = np.asarray(classes)
    if classes.size and (classes.min() < 0 or classes.max() > 9):
        raise ValueError("Classe CIFAR-10 fora do intervalo 0..9")
    return tabela[classes]


def indices_validacao(y_treino_original: np.ndarray, semente: int = 42) -> np.ndarray:
    """Índices (do treino original) que formam a validação."""
    indices = np.arange(len(y_treino_original))
    _, val = train_test_split(
        indices,
        test_size=TAMANHO_VALIDACAO,
        stratify=y_treino_original,
        random_state=semente,
    )
    return np.sort(val)


def preparar_cifar10(pasta_brutos: Path, pasta_divisoes: Path, semente: int = 42) -> pd.DataFrame:
    dados = carregar_cifar10(obter_cifar10(pasta_brutos))
    val = indices_validacao(dados["y_treino_original"], semente)
    pasta_divisoes.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"indice_treino_original": val}).to_csv(
        pasta_divisoes / "cifar10_validacao_indices.csv", index=False
    )
    return contagens_cifar10(dados["y_treino_original"], dados["y_teste"], val)


def contagens_cifar10(y_treino_original, y_teste, val) -> pd.DataFrame:
    mascara = np.zeros(len(y_treino_original), dtype=bool)
    mascara[val] = True
    linhas = {}
    for nome, y in (
        ("treino", y_treino_original[~mascara]),
        ("validacao", y_treino_original[mascara]),
        ("teste", y_teste),
    ):
        b = para_binario(y)
        linhas[nome] = {"fora_da_politica": int((b == 0).sum()), "permitida": int((b == 1).sum())}
    return pd.DataFrame(linhas).T


def carregar_divisoes(pasta_brutos: Path, pasta_divisoes: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Recria treino/validação/teste a partir dos índices versionados.

    Devolve imagens uint8 (N, 32, 32, 3) e rótulos binários (1 = permitida).
    """
    dados = carregar_cifar10(obter_cifar10(pasta_brutos))
    val = pd.read_csv(pasta_divisoes / "cifar10_validacao_indices.csv")["indice_treino_original"].to_numpy()
    mascara = np.zeros(len(dados["y_treino_original"]), dtype=bool)
    mascara[val] = True
    x, y = dados["x_treino_original"], dados["y_treino_original"]
    return {
        "treino": (x[~mascara], para_binario(y[~mascara])),
        "validacao": (x[mascara], para_binario(y[mascara])),
        "teste": (dados["x_teste"], para_binario(dados["y_teste"])),
    }
