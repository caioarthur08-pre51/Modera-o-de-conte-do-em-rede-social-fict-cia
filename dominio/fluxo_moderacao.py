"""Inferência operacional com limiares da validação e revisão humana."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from dominio.fila_revisao import adicionar


RAIZ = Path(__file__).resolve().parents[1]
ETAPA08 = RAIZ / "experimentos" / "etapa08"
ETAPA09 = RAIZ / "experimentos" / "etapa09"
PESOS = RAIZ / "modelos_salvos"


def _config(caminho: Path, checkpoint: Path) -> dict:
    if not caminho.is_file():
        raise FileNotFoundError(f"Configuração ausente: {caminho}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint ausente: {checkpoint}")
    config = json.loads(caminho.read_text(encoding="utf-8"))
    atual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if config["checkpoint_sha256"] != atual:
        raise ValueError(f"Configuração e checkpoint divergem: {checkpoint.name}. Recalibre na validação.")
    return config


def escolher_modelo_texto(preferencia: str) -> str:
    if preferencia != "auto":
        return preferencia
    bert = PESOS / "bert_fine_tuning.pt"
    if bert.exists():
        config = _config(ETAPA08 / "limiares_moderacao.json", bert)
        if config["modelo"] == "bert_fine_tuning":
            return "bert"
    if (PESOS / "lstm_tf.keras").exists():
        return "lstm-tf"
    raise FileNotFoundError(
        "Nenhum checkpoint textual disponível. Execute: python -m treino.treinar_demo_etapa09"
    )


@lru_cache(maxsize=1)
def _lstm():
    import tensorflow as tf
    from dados.pipeline_textual import PipelineTextual

    modelo = tf.keras.models.load_model(PESOS / "lstm_tf.keras", compile=False)
    pipeline = PipelineTextual.carregar(PESOS / "pipeline_lstm.json")
    return modelo, pipeline


@lru_cache(maxsize=1)
def _bert():
    from modelos.inferencia_bert import carregar_bert

    return carregar_bert("fine_tuning")


def decidir_texto(probabilidade: float, config: dict) -> str:
    # A meta para bloqueio automático não foi atingida na validação.
    return "liberar" if probabilidade < config["limiar_liberacao"] else "revisar"


def decidir_imagem(probabilidade_permitida: float, config: dict) -> str:
    confianca = max(probabilidade_permitida, 1 - probabilidade_permitida)
    if confianca < config["limiar_confianca_revisao"]:
        return "revisar"
    return "liberar" if probabilidade_permitida >= config["limiar_classe_permitida"] else "restringir"


def inferir_texto(texto: str, preferencia: str = "auto") -> dict:
    if not texto or not texto.strip():
        raise ValueError("O texto não pode ser vazio.")
    modelo_nome = escolher_modelo_texto(preferencia)
    if modelo_nome == "bert":
        config = _config(ETAPA08 / "limiares_moderacao.json", PESOS / "bert_fine_tuning.pt")
        from modelos.inferencia_bert import prever_textos

        modelo, tokenizador, dispositivo = _bert()
        p = float(prever_textos([texto], modelo, tokenizador, dispositivo)[0])
    elif modelo_nome == "lstm-tf":
        config = _config(ETAPA09 / "limiares_lstm_tf.json", PESOS / "lstm_tf.keras")
        modelo, pipeline = _lstm()
        p = float(modelo.predict(pipeline.transformar([texto]), verbose=0).reshape(-1)[0])
    else:
        raise ValueError("A demonstração operacional aceita bert, lstm-tf ou auto.")
    acao = decidir_texto(p, config)
    saida = {
        "tipo": "texto", "modelo": modelo_nome, "probabilidade_toxico": p,
        "classe": "toxico" if p >= config["limiar_binario_f1"] else "nao_toxico",
        "limiar_liberacao": config["limiar_liberacao"],
        "limiar_binario": config["limiar_binario_f1"],
        "bloqueio_automatico": False, "acao": acao,
        "motivo": "probabilidade acima da faixa de liberação" if acao == "revisar" else "abaixo do limiar de triagem",
    }
    if acao == "revisar":
        saida["caso_id"] = adicionar("texto", p, "triagem textual incerta")
    return saida


def inferir_imagem(caminho: str) -> dict:
    from modelos.cnn_tf import prever_imagem

    config = _config(ETAPA09 / "limiar_imagem.json", PESOS / "cnn_tf.keras")
    saida_modelo = prever_imagem(caminho)
    p = saida_modelo["probabilidade_permitida"]
    acao = decidir_imagem(p, config)
    saida = {
        "tipo": "imagem", "modelo": "cnn_tf", "probabilidade_permitida": p,
        "classe": saida_modelo["classe"], "confianca": saida_modelo["confianca"],
        "limiar_confianca_revisao": config["limiar_confianca_revisao"],
        "acao": acao,
        "motivo": (
            "baixa confiança; revisão humana" if acao == "revisar"
            else "categoria compatível com fotos de pets" if acao == "liberar"
            else "fora da política temática; conteúdo neutro"
        ),
    }
    if acao == "revisar":
        saida["caso_id"] = adicionar("imagem", p, "classificação visual incerta")
    return saida
