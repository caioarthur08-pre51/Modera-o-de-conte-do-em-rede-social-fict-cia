"""CNN própria e baseline MLP para imagens (item 3.2), em TensorFlow/Keras.

Tarefa: imagem 32×32 RGB -> probabilidade de ser "permitida" (gato, cão ou
ave) na política FICTÍCIA da plataforma. Saída binária com sigmoide.

Pré-processamento ÚNICO (usado no treino e em `prever_imagem`):
    RGB, 32×32 (redimensiona com bilinear se precisar), valores 0..255.
A divisão por 255 fica DENTRO do modelo (camada Rescaling), então quem
chama o modelo não precisa lembrar de normalizar.

Arquitetura da CNN (padding "same" mantém o tamanho; cada MaxPool 2×2 divide por 2):

    entrada            32×32×3
    Rescaling 1/255    32×32×3
    Conv 3×3, 32, ReLU 32×32×32   params = 3·3·3·32 + 32   = 896
    MaxPool 2×2        16×16×32
    Conv 3×3, 64, ReLU 16×16×64   params = 3·3·32·64 + 64  = 18 496
    MaxPool 2×2         8×8×64
    Conv 3×3, 128,ReLU  8×8×128   params = 3·3·64·128 + 128 = 73 856
    MaxPool 2×2         4×4×128
    Dropout 0,25
    Flatten            2048
    Dense 64, ReLU                params = 2048·64 + 64    = 131 136
    Dropout 0,5
    Dense 1, sigmoide             params = 64 + 1          = 65
                                  total                    = 224 449

Sem padding ("valid"), cada Conv 3×3 tiraria 2 pixels de cada dimensão
(32 -> 30), e o mapa encolheria mais rápido.

Baseline MLP com os MESMOS pixels achatados (3072 valores):
    Flatten 3072 -> Dense 128 ReLU (393 344 params!) -> Dropout 0,3
    -> Dense 64 ReLU (8 256) -> Dense 1 (65)          total = 401 665
A primeira camada densa da MLP sozinha tem mais parâmetros que a CNN inteira:
a convolução reaproveita o mesmo filtro 3×3 em todas as posições.

ReLU nas camadas ocultas: escolha justificada na etapa 03 (fundamentos/README.md).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from dados.imagens_cifar10 import ROTULOS_BINARIOS

FORMATO_ENTRADA = (32, 32, 3)
RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_MODELO = RAIZ / "modelos_salvos" / "cnn_tf.keras"
CAMINHO_INFO = RAIZ / "modelos_salvos" / "cnn_tf_info.json"
LIMIAR_PADRAO = 0.5

# Intensidade do aumento de dados (aplicado SÓ no treino) — simula repostagem.
AUMENTO = {
    "recorte_preenchimento_px": 4,   # recorte aleatório 32×32 após borda espelhada de 4 px
    "ruido_desvio": 8.0,             # ruído gaussiano, escala 0..255
    "jpeg_qualidade_min": 40,        # compressão JPEG com qualidade sorteada
    "jpeg_qualidade_max": 90,
}


# ------------------------------------------------------------------ modelos


def construir_cnn(dropout_conv: float = 0.25, dropout_densa: float = 0.5) -> tf.keras.Model:
    camadas = tf.keras.layers
    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=FORMATO_ENTRADA),
            camadas.Rescaling(1.0 / 255, name="escala"),
            camadas.Conv2D(32, 3, padding="same", activation="relu", name="conv1"),
            camadas.MaxPooling2D(2, name="pool1"),
            camadas.Conv2D(64, 3, padding="same", activation="relu", name="conv2"),
            camadas.MaxPooling2D(2, name="pool2"),
            camadas.Conv2D(128, 3, padding="same", activation="relu", name="conv3"),
            camadas.MaxPooling2D(2, name="pool3"),
            camadas.Dropout(dropout_conv, name="dropout_conv"),
            camadas.Flatten(name="achatar"),
            camadas.Dense(64, activation="relu", name="densa"),
            camadas.Dropout(dropout_densa, name="dropout_densa"),
            camadas.Dense(1, activation="sigmoid", name="saida"),
        ],
        name="cnn_moderacao",
    )


def construir_mlp_imagens() -> tf.keras.Model:
    camadas = tf.keras.layers
    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=FORMATO_ENTRADA),
            camadas.Rescaling(1.0 / 255, name="escala"),
            camadas.Flatten(name="achatar"),
            camadas.Dense(128, activation="relu", name="densa1"),
            camadas.Dropout(0.3, name="dropout"),
            camadas.Dense(64, activation="relu", name="densa2"),
            camadas.Dense(1, activation="sigmoid", name="saida"),
        ],
        name="mlp_pixels",
    )


def parametros_por_camada(modelo: tf.keras.Model) -> list[dict]:
    return [
        {"camada": c.name, "tipo": type(c).__name__, "saida": str(c.output.shape[1:]), "parametros": int(c.count_params())}
        for c in modelo.layers
    ]


# --------------------------------------------------------- aumento de dados


def aumentar(imagem: tf.Tensor, semente: tf.Tensor) -> tf.Tensor:
    """Recorte + ruído + compressão JPEG em UMA imagem uint8 (32, 32, 3).

    Usa operações "stateless" com semente explícita: o mesmo par
    (semente, imagem) sempre gera a mesma versão aumentada.
    """
    s = tf.random.experimental.stateless_split(semente, 3)
    borda = AUMENTO["recorte_preenchimento_px"]
    x = tf.pad(imagem, [[borda, borda], [borda, borda], [0, 0]], mode="REFLECT")  # borda espelhada
    x = tf.image.stateless_random_crop(x, size=FORMATO_ENTRADA, seed=s[0])
    x = tf.image.stateless_random_jpeg_quality(
        x, AUMENTO["jpeg_qualidade_min"], AUMENTO["jpeg_qualidade_max"], seed=s[1]
    )
    x = tf.cast(x, tf.float32)
    x = x + tf.random.stateless_normal(tf.shape(x), seed=s[2], stddev=AUMENTO["ruido_desvio"])
    # A compressão JPEG perde a forma estática no grafo de tf.data. Sem esta
    # garantia, Flatten não consegue determinar as dimensões durante fit().
    return tf.ensure_shape(tf.clip_by_value(x, 0.0, 255.0), FORMATO_ENTRADA)


def criar_dataset(x, y, lote: int, treino: bool, aumento: bool = False, semente: int = 42) -> tf.data.Dataset:
    """Validação/teste: nunca embaralham nem aumentam."""
    ds = tf.data.Dataset.from_tensor_slices((x, y.astype("float32")))
    if treino:
        ds = ds.shuffle(len(x), seed=semente, reshuffle_each_iteration=True)
    if treino and aumento:
        sementes = tf.data.Dataset.random(seed=semente).batch(2)
        ds = tf.data.Dataset.zip((ds, sementes)).map(
            lambda par, s: (aumentar(par[0], s), par[1]), num_parallel_calls=tf.data.AUTOTUNE
        )
    else:
        ds = ds.map(lambda img, rot: (tf.cast(img, tf.float32), rot))
    return ds.batch(lote).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------- inferência


def carregar_imagem(caminho: str | Path) -> np.ndarray:
    """Mesmo pré-processamento do treino: RGB, 32×32, float 0..255, (1, 32, 32, 3)."""
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"Imagem não encontrada: {caminho}")
    with Image.open(caminho) as img:
        img = img.convert("RGB")
        if img.size != FORMATO_ENTRADA[:2]:
            img = img.resize(FORMATO_ENTRADA[:2], Image.BILINEAR)
        return np.asarray(img, dtype="float32")[None, ...]


def validar_lote(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    if x.ndim == 3:
        x = x[None, ...]
    if x.ndim != 4 or x.shape[1:] != FORMATO_ENTRADA:
        raise ValueError(f"Esperado lote (n, 32, 32, 3); recebido {x.shape}")
    if x.shape[0] == 0:
        raise ValueError("Lote vazio")
    return x


def prever_lote(modelo: tf.keras.Model, x: np.ndarray) -> np.ndarray:
    """Probabilidades de 'permitida', forma (n,)."""
    return modelo.predict(validar_lote(x), verbose=0).reshape(-1)


_CACHE: dict = {}


def carregar_modelo(caminho: Path = CAMINHO_MODELO) -> tuple[tf.keras.Model, dict]:
    caminho = Path(caminho)
    if caminho not in _CACHE:
        if not caminho.exists():
            raise FileNotFoundError(
                f"{caminho} não existe. Gere com: python main.py treinar --modelo cnn"
            )
        info_arq = caminho.with_name(caminho.stem + "_info.json")
        info = json.loads(info_arq.read_text(encoding="utf-8")) if info_arq.exists() else {}
        _CACHE[caminho] = (tf.keras.models.load_model(caminho), info)
    return _CACHE[caminho]


def prever_imagem(caminho: str | Path, caminho_modelo: Path = CAMINHO_MODELO) -> dict:
    """Classifica uma imagem do disco com o mesmo pré-processamento do treino."""
    modelo, info = carregar_modelo(caminho_modelo)
    p = float(prever_lote(modelo, carregar_imagem(caminho))[0])
    limiar = info.get("limiar", LIMIAR_PADRAO)
    return {
        "arquivo": str(caminho),
        "probabilidade_permitida": p,
        "classe": ROTULOS_BINARIOS[int(p >= limiar)],
        "confianca": max(p, 1 - p),
        "versao_modelo": info.get("versao", "desconhecida"),
    }


def salvar_modelo(modelo: tf.keras.Model, info: dict, caminho: Path = CAMINHO_MODELO) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(caminho)
    info = {"versao": f"cnn_tf-{date.today().isoformat()}", "limiar": LIMIAR_PADRAO, **info}
    caminho.with_name(caminho.stem + "_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _CACHE.pop(caminho, None)
