"""Extracao de embeddings e busca por similaridade."""

import numpy as np
import torch
import torch.nn.functional as F

from dados.pipeline_bert import tokenizar_textos


def extrair_embeddings(
    textos,
    modelo,
    tokenizador,
    dispositivo,
    batch_size=32,
):
    """Gera embeddings normalizados por mean pooling.

    O pooling considera tokens validos, incluindo CLS
    e SEP, e exclui os tokens de padding.
    """

    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo.")

    textos = list(textos)
    modelo.eval()

    dimensao = modelo.config.hidden_size

    if not textos:
        return np.empty(
            (0, dimensao), dtype=np.float32
        )

    resultados = []

    with torch.inference_mode():
        for inicio in range(0, len(textos), batch_size):

            lote = textos[inicio:inicio + batch_size]

            entradas = tokenizar_textos(
                lote, tokenizador
            )

            input_ids = entradas["input_ids"].to(
                dispositivo
            )

            attention_mask = entradas[
                "attention_mask"
            ].to(dispositivo)

            saida = modelo.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )

            estados = saida.last_hidden_state.float()

            mascara = attention_mask.unsqueeze(-1).float()

            soma = (estados * mascara).sum(dim=1)

            quantidade = mascara.sum(dim=1).clamp(min=1)

            embeddings = soma / quantidade

            embeddings = F.normalize(
                embeddings, p=2, dim=1
            )

            resultados.append(
                embeddings.cpu().numpy()
            )

    return np.concatenate(
        resultados, axis=0
    ).astype(np.float32)


def similaridade_cosseno(vetor_a, vetor_b):
    """Calcula similaridade cosseno entre dois vetores."""

    a = np.asarray(vetor_a, dtype=np.float32)
    b = np.asarray(vetor_b, dtype=np.float32)

    denominador = np.linalg.norm(a) * np.linalg.norm(b)

    if denominador == 0:
        raise ValueError("Vetor com norma zero.")

    return float(
        np.clip(np.dot(a, b) / denominador, -1, 1)
    )


class BuscadorSimilares:
    """Busca candidatos semelhantes para revisao humana."""

    def __init__(
        self,
        modelo,
        tokenizador,
        dispositivo,
        embeddings,
        ids,
        limiar,
    ):
        self.modelo = modelo
        self.tokenizador = tokenizador
        self.dispositivo = dispositivo

        self.embeddings = np.asarray(
            embeddings, dtype=np.float32
        )

        self.ids = list(ids)
        self.limiar = float(limiar)

        if self.embeddings.ndim != 2:
            raise ValueError("Indice deve ser bidimensional.")

        if len(self.ids) != len(self.embeddings):
            raise ValueError("IDs e embeddings incompativeis.")

        if self.embeddings.shape[1] != modelo.config.hidden_size:
            raise ValueError("Dimensao do indice invalida.")

        if not np.isfinite(self.embeddings).all():
            raise ValueError("Indice contem valores invalidos.")

        if not np.allclose(
            np.linalg.norm(self.embeddings, axis=1),
            1.0,
            atol=1e-5,
        ):
            raise ValueError("Indice nao normalizado.")

        if not -1 <= self.limiar <= 1:
            raise ValueError("Limiar invalido.")

    def buscar_similares(self, texto, k=5):
        """Retorna os k candidatos em ordem decrescente."""

        if not isinstance(texto, str) or not texto.strip():
            raise ValueError("Texto vazio ou invalido.")

        if not isinstance(k, int) or k <= 0:
            raise ValueError("k deve ser inteiro positivo.")

        consulta = extrair_embeddings(
            [texto],
            self.modelo,
            self.tokenizador,
            self.dispositivo,
        )[0]

        scores = np.clip(
            self.embeddings @ consulta,
            -1,
            1,
        )

        ordem = np.argsort(
            -scores, kind="stable"
        )[:k]

        resultados = []

        for i in ordem:
            score = float(scores[i])

            resultados.append({
                "id": str(self.ids[i]),
                "similaridade": score,
                "acima_do_limiar": score >= self.limiar,
                "acao": "revisao_humana",
            })

        return resultados
