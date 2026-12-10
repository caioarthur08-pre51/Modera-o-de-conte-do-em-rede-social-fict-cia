"""Pré-processamento textual compartilhado pelas LSTMs."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


PAD = "<pad>"
UNK = "<unk>"
PAD_ID = 0
UNK_ID = 1
VOCAB_MAXIMO = 20000


def normalizar(texto: str) -> str:
    """Normaliza o texto preservando acentos e pontuação."""
    texto = unicodedata.normalize("NFKC", str(texto))
    texto = texto.lower()
    return " ".join(texto.split())


def tokenizar(texto: str) -> list[str]:
    """Separa palavras, marcadores, pontuação e símbolos."""
    texto = normalizar(texto)

    return re.findall(
        r"<(?:url|email|usuario|telefone)>|\w+|[^\w\s]",
        texto
    )


class PipelineTextual:
    """Vocabulário e comprimento ajustados somente no treino."""

    def __init__(self, vocab_maximo: int = VOCAB_MAXIMO):
        if vocab_maximo < 2:
            raise ValueError("Vocabulário deve ter ao menos 2 posições.")

        self.vocab_maximo = vocab_maximo
        self.vocab = {PAD: PAD_ID, UNK: UNK_ID}
        self.max_len = None

    def ajustar(self, textos):
        """Constrói o vocabulário usando textos de treino."""
        sequencias = [tokenizar(t) for t in textos]

        if not sequencias:
            raise ValueError("Conjunto de treinamento vazio.")

        frequencias = Counter(
            token
            for sequencia in sequencias
            for token in sequencia
        )

        tokens = sorted(
            frequencias,
            key=lambda t: (-frequencias[t], t)
        )

        self.vocab = {PAD: PAD_ID, UNK: UNK_ID}

        for token in tokens:
            if len(self.vocab) >= self.vocab_maximo:
                break

            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

        comprimentos = [len(s) for s in sequencias]

        self.max_len = max(
            1,
            int(np.ceil(np.percentile(comprimentos, 99)))
        )

        return self

    def codificar(self, texto: str) -> list[int]:
        """Converte um comentário em uma sequência fixa."""
        if self.max_len is None:
            raise RuntimeError("Pipeline ainda não ajustado.")

        tokens = tokenizar(texto)

        ids = [
            self.vocab.get(token, UNK_ID)
            for token in tokens
        ]

        if not ids:
            ids = [UNK_ID]

        ids = ids[:self.max_len]

        ids += [PAD_ID] * (self.max_len - len(ids))

        return ids

    def transformar(self, textos) -> np.ndarray:
        """Converte uma coleção de textos em uma matriz."""
        if self.max_len is None:
            raise RuntimeError("Pipeline ainda não ajustado.")

        return np.asarray(
            [self.codificar(t) for t in textos],
            dtype=np.int64
        ).reshape(-1, self.max_len)

    def salvar(self, caminho):
        """Salva a configuração para inferências futuras."""
        if self.max_len is None:
            raise RuntimeError("Pipeline ainda não ajustado.")

        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)

        configuracao = {
            "versao": 1,
            "vocab_maximo": self.vocab_maximo,
            "vocab": self.vocab,
            "max_len": self.max_len
        }

        caminho.write_text(
            json.dumps(
                configuracao,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    @classmethod
    def carregar(cls, caminho):
        """Restaura um pipeline previamente ajustado."""
        configuracao = json.loads(
            Path(caminho).read_text(encoding="utf-8")
        )

        pipeline = cls(configuracao["vocab_maximo"])
        pipeline.vocab = configuracao["vocab"]
        pipeline.max_len = configuracao["max_len"]

        return pipeline


def carregar_particao(nome: str):
    """Carrega uma partição processada do ToLD-Br."""
    if nome not in ("treino", "validacao", "teste"):
        raise ValueError(f"Partição inválida: {nome}")

    pasta = Path(__file__).resolve().parent / "processados"

    dados = pd.read_csv(
        pasta / f"toldbr_{nome}.csv",
        keep_default_na=False
    )

    textos = dados["texto"].astype(str).tolist()
    rotulos = dados["rotulo"].to_numpy(dtype=np.int64)

    return textos, rotulos
