"""Etapa 04: forma da saída da CNN/MLP, parâmetros, aumento e prever_imagem."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from modelos import cnn_tf  # noqa: E402
from treino.treinar_cnn import metricas, pesos_de_classe  # noqa: E402


@pytest.fixture(scope="module")
def cnn():
    return cnn_tf.construir_cnn()


@pytest.mark.parametrize("n", [1, 7])
def test_forma_da_saida(cnn, n):
    x = np.random.default_rng(0).integers(0, 256, (n, 32, 32, 3))
    p = cnn_tf.prever_lote(cnn, x)
    assert p.shape == (n,) and np.all((p >= 0) & (p <= 1))
    assert cnn_tf.prever_lote(cnn_tf.construir_mlp_imagens(), x).shape == (n,)


def test_imagem_sem_dimensao_de_lote(cnn):
    assert cnn_tf.prever_lote(cnn, np.zeros((32, 32, 3))).shape == (1,)


@pytest.mark.parametrize("forma", [(1, 28, 28, 3), (1, 32, 32, 1), (32, 32), (0, 32, 32, 3)])
def test_dimensoes_invalidas(cnn, forma):
    with pytest.raises(ValueError):
        cnn_tf.prever_lote(cnn, np.zeros(forma))


def test_camadas_obrigatorias_e_parametros(cnn):
    tipos = {type(c).__name__ for c in cnn.layers}
    assert {"Conv2D", "MaxPooling2D", "Dropout", "Dense"} <= tipos
    por_camada = {r["camada"]: r["parametros"] for r in cnn_tf.parametros_por_camada(cnn)}
    assert por_camada["conv1"] == 3 * 3 * 3 * 32 + 32 == 896
    assert por_camada["densa"] == 4 * 4 * 128 * 64 + 64
    assert cnn.count_params() == 224_449
    assert cnn_tf.construir_mlp_imagens().get_layer("densa1").count_params() == 3072 * 128 + 128


def test_aumento_mantem_forma_e_e_reprodutivel():
    img = tf.constant(np.random.default_rng(1).integers(0, 256, (32, 32, 3)), dtype=tf.uint8)
    semente = tf.constant([42, 1], dtype=tf.int64)
    a, b = cnn_tf.aumentar(img, semente), cnn_tf.aumentar(img, semente)
    assert a.shape == (32, 32, 3) and a.dtype == tf.float32
    assert np.allclose(a, b)
    assert not np.allclose(a, tf.cast(img, tf.float32))
    assert float(tf.reduce_min(a)) >= 0 and float(tf.reduce_max(a)) <= 255


def test_validacao_nao_e_aumentada():
    x = np.random.default_rng(2).integers(0, 256, (6, 32, 32, 3)).astype("uint8")
    y = np.array([0, 1, 0, 1, 0, 1])
    lote = next(iter(cnn_tf.criar_dataset(x, y, 6, treino=False)))[0].numpy()
    assert np.array_equal(lote, x.astype("float32"))


def test_dataset_aumentado_mantem_forma_estatica():
    x = np.random.default_rng(3).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    y = np.array([0, 1, 0, 1])
    ds = cnn_tf.criar_dataset(x, y, 2, treino=True, aumento=True)
    assert ds.element_spec[0].shape == (None, 32, 32, 3)
    assert next(iter(ds))[0].shape == (2, 32, 32, 3)


def test_prever_imagem_por_caminho(tmp_path, cnn):
    from PIL import Image

    caminho_modelo = tmp_path / "cnn.keras"
    cnn_tf.salvar_modelo(cnn, {"execucao": "teste"}, caminho_modelo)
    foto = tmp_path / "foto.png"
    Image.fromarray(np.full((64, 48, 3), 120, dtype="uint8")).save(foto)  # tamanho diferente de 32×32
    r = cnn_tf.prever_imagem(foto, caminho_modelo)
    assert r["classe"] in ("permitida", "fora_da_politica")
    assert 0 <= r["probabilidade_permitida"] <= 1 and r["versao_modelo"].startswith("cnn_tf-")
    # mesmo pré-processamento: resultado igual ao do array redimensionado
    direto = cnn_tf.prever_lote(cnn, cnn_tf.carregar_imagem(foto))[0]
    assert r["probabilidade_permitida"] == pytest.approx(float(direto), abs=1e-6)
    with pytest.raises(FileNotFoundError):
        cnn_tf.prever_imagem(tmp_path / "nao_existe.png", caminho_modelo)


def test_pesos_de_classe_e_classe_ausente():
    assert pesos_de_classe(np.array([0, 0, 0, 1])) == {0: pytest.approx(4 / 6), 1: pytest.approx(2.0)}
    with pytest.raises(ValueError):
        pesos_de_classe(np.zeros(5, dtype=int))
    m = metricas(np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.7, 0.3]))  # só uma classe no lote
    assert m["acuracia"] == 0.75 and np.isnan(m["auc"])
