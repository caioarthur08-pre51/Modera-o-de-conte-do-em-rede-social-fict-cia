
import numpy as np

from dados.pipeline_textual import PipelineTextual
from avaliacao.metricas_textuais import calcular_metricas


def criar_pipeline():
    pipeline = PipelineTextual(vocab_maximo=100)

    pipeline.ajustar([
        "Bom dia para todos!",
        "Hoje está um dia bonito.",
        "Respeite as outras pessoas.",
        "Vamos estudar juntos."
    ])

    return pipeline


def test_entrada_vazia():
    pipeline = criar_pipeline()

    x = pipeline.transformar([""])[0]

    assert x[0] == 1
    assert np.all(x[1:] == 0)


def test_palavra_desconhecida():
    pipeline = criar_pipeline()

    x = pipeline.transformar(
        ["xyzabc987token"]
    )[0]

    assert x[0] == 1


def test_padding():
    pipeline = criar_pipeline()

    x = pipeline.transformar(["Bom"])[0]

    assert len(x) == pipeline.max_len
    assert x[-1] == 0


def test_truncamento():
    pipeline = criar_pipeline()

    x = pipeline.transformar(
        ["palavra " * 1000]
    )[0]

    assert len(x) == pipeline.max_len
    assert np.all(x != 0)


def test_consistencia():
    pipeline = criar_pipeline()

    a = pipeline.transformar(["Bom dia!"])
    b = pipeline.transformar(["Bom dia!"])

    assert np.array_equal(a, b)


def test_serializacao_pipeline(tmp_path):
    pipeline = criar_pipeline()

    caminho = tmp_path / "pipeline.json"

    pipeline.salvar(caminho)

    recuperado = PipelineTextual.carregar(caminho)

    textos = [
        "Bom dia!",
        "",
        "xyzabc987token"
    ]

    assert np.array_equal(
        pipeline.transformar(textos),
        recuperado.transformar(textos)
    )


def test_metricas_classificacao():
    y = [0, 0, 1, 1, 1, 0]

    probabilidades = [
        0.1, 0.8, 0.9, 0.7, 0.3, 0.2
    ]

    resultado = calcular_metricas(
        y, probabilidades
    )

    assert np.isclose(
        resultado["acuracia"], 2 / 3
    )

    assert np.isclose(
        resultado["f1_toxica"], 2 / 3
    )

    assert resultado["matriz_confusao"] == [
        [2, 1],
        [1, 2]
    ]


def test_metricas_classe_ausente():
    resultado = calcular_metricas(
        [0, 0, 0],
        [0.1, 0.2, 0.3]
    )

    assert resultado["f1_toxica"] == 0
    assert resultado["recall"] == 0
    assert resultado["auc"] is None
