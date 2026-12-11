"""Regenera a LSTM da demonstração quando o checkpoint BERT não está disponível.

Usa as divisões ToLD-Br existentes. O limiar é escolhido na validação; o teste
é consultado uma única vez depois de fixar o modelo e os limiares.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from avaliacao.limiares import calibrar_limiares, resumir_acoes
from avaliacao.metricas_textuais import calcular_metricas
from dados.pipeline_textual import PipelineTextual, carregar_particao
from modelos.lstm_tf import criar_modelo


RAIZ = Path(__file__).resolve().parents[1]
MODELOS = RAIZ / "modelos_salvos"
SAIDA = RAIZ / "experimentos" / "etapa09"


def executar(epocas: int = 6) -> dict:
    tf.keras.utils.set_random_seed(42)
    treino_x, treino_y = carregar_particao("treino")
    val_x, val_y = carregar_particao("validacao")
    pipeline = PipelineTextual().ajustar(treino_x)
    x_treino = pipeline.transformar(treino_x).astype(np.int32)
    x_val = pipeline.transformar(val_x).astype(np.int32)
    modelo = criar_modelo(len(pipeline.vocab), pipeline.max_len)
    inicio = time.perf_counter()
    historia = modelo.fit(
        x_treino, treino_y, validation_data=(x_val, val_y), epochs=epocas,
        batch_size=64, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )],
    ).history
    tempo = time.perf_counter() - inicio
    MODELOS.mkdir(exist_ok=True)
    SAIDA.mkdir(parents=True, exist_ok=True)
    caminho = MODELOS / "lstm_tf.keras"
    modelo.save(caminho)
    pipeline.salvar(MODELOS / "pipeline_lstm.json")
    p_val = modelo.predict(x_val, batch_size=128, verbose=0).reshape(-1)
    config, _ = calibrar_limiares(val_y, p_val)
    config.update({
        "modelo": "lstm_tf", "seed": 42,
        "checkpoint_sha256": hashlib.sha256(caminho.read_bytes()).hexdigest(),
        "teste_utilizado_na_calibracao": False,
    })
    config["acoes_validacao"] = resumir_acoes(val_y, p_val, config)
    (SAIDA / "limiares_lstm_tf.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    teste_x, teste_y = carregar_particao("teste")
    p_teste = modelo.predict(
        pipeline.transformar(teste_x).astype(np.int32), batch_size=128, verbose=0
    ).reshape(-1)
    resultado = {
        "modelo": "lstm_tf_demo_etapa09", "seed": 42,
        "n_treino": len(treino_y), "n_validacao": len(val_y), "n_teste": len(teste_y),
        "epocas_executadas": len(historia["loss"]), "tempo_treino_s": tempo,
        "parametros": modelo.count_params(),
        "versoes": {"tensorflow": tf.__version__, "numpy": np.__version__},
        "dispositivo": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "checkpoint_sha256": config["checkpoint_sha256"],
        "historico": {k: [float(v) for v in a] for k, a in historia.items()},
        "metricas_validacao": calcular_metricas(val_y, p_val, config["limiar_binario_f1"]),
        "metricas_teste": calcular_metricas(teste_y, p_teste, config["limiar_binario_f1"]),
        "acoes_teste": resumir_acoes(teste_y, p_teste, config),
    }
    (SAIDA / "lstm_tf_demo_resultado.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resultado


if __name__ == "__main__":
    print(json.dumps(executar(), ensure_ascii=False, indent=2))
