"""Faixa de revisão da CNN, fixada apenas com a validação CIFAR-10."""

import hashlib
import json
from pathlib import Path

import numpy as np

from avaliacao.experimento_imagem import carregar_validacao_imagens
from modelos.cnn_tf import CAMINHO_MODELO, carregar_modelo, prever_lote


DESTINO = Path(__file__).resolve().parents[1] / "experimentos" / "etapa09" / "limiar_imagem.json"


def executar() -> dict:
    x, y = carregar_validacao_imagens()
    modelo, _ = carregar_modelo()
    p = np.concatenate([prever_lote(modelo, lote) for lote in np.array_split(x, 40)])
    confianca = np.maximum(p, 1 - p)
    limiar = float(np.quantile(confianca, 0.10))
    revisao = confianca < limiar
    erro = (p >= 0.5) != y
    config = {
        "modelo": "cnn_tf", "particao_calibracao": "validacao", "n_amostras": len(y),
        "limiar_classe_permitida": 0.5, "limiar_confianca_revisao": limiar,
        "fracao_revisao_alvo": 0.10, "casos_revisao": int(revisao.sum()),
        "taxa_erro_revisao": float(erro[revisao].mean()),
        "taxa_erro_restante": float(erro[~revisao].mean()),
        "checkpoint_sha256": hashlib.sha256(CAMINHO_MODELO.read_bytes()).hexdigest(),
        "teste_utilizado_na_calibracao": False,
    }
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    DESTINO.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return config


if __name__ == "__main__":
    print(json.dumps(executar(), indent=2, ensure_ascii=False))
