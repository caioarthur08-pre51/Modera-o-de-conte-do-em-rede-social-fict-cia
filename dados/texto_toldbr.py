"""ToLD-Br: obtenção, regra de rótulo, anonimização, quase duplicatas e divisão.

Fluxo (nesta ordem, para não vazar informação do teste):
    1. baixar a versão fixada do CSV e conferir o SHA-256;
    2. converter os votos em rótulo binário com UMA regra documentada;
    3. substituir identificadores (perfis, URLs, e-mails, telefones) e
       excluir textos com números de documento;
    4. agrupar textos idênticos ou quase idênticos;
    5. dividir os GRUPOS em treino/validação/teste de forma estratificada.

Vocabulário, normalização para os modelos, augmentation e limiares só serão
ajustados depois, usando apenas o treino. Os textos nunca entram no Git: só
o arquivo de IDs `dados/divisoes/toldbr_divisao.csv`.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Versão fixada: commit do repositório dos autores usado pelo grupo.
COMMIT_TOLDBR = "6b325d26a9d25b321a3e9ba98ef98832b56729f5"
URL_TOLDBR = (
    "https://raw.githubusercontent.com/joaoaleite/ToLD-Br/"
    f"{COMMIT_TOLDBR}/ToLD-BR.csv"
)
SHA256_TOLDBR = "a905b90d5886b9c80d737aa26c41dd29077155f23b9b857080634a78f8203c90"
CATEGORIAS = ("homophobia", "obscene", "insult", "racism", "misogyny", "xenophobia")

# Regra de rótulo v1 (única regra usada no treino):
# tóxico = pelo menos 2 dos 3 anotadores marcaram A MESMA categoria.
VERSAO_REGRA = "v1-maioria-2de3-em-qualquer-categoria"
VOTOS_MINIMOS = 2

PROPORCOES = {"treino": 0.70, "validacao": 0.15, "teste": 0.15}

# ---------------------------------------------------------------- obtenção


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def obter_toldbr(pasta_brutos: Path) -> Path:
    """Baixa o CSV fixado (se ainda não existir) e confere a integridade."""
    pasta_brutos.mkdir(parents=True, exist_ok=True)
    destino = pasta_brutos / "ToLD-BR.csv"
    if not destino.exists():
        print(f"Baixando ToLD-Br ({COMMIT_TOLDBR[:7]})...")
        urllib.request.urlretrieve(URL_TOLDBR, destino)
    obtido = sha256_arquivo(destino)
    if obtido != SHA256_TOLDBR:
        raise RuntimeError(
            f"SHA-256 diferente do registrado ({obtido}). A versão mudou; "
            "registre a nova versão em dados/README.md antes de usar."
        )
    return destino


# ------------------------------------------------------------------ rótulo


def rotulo_toxico(votos: pd.DataFrame, minimo: int = VOTOS_MINIMOS) -> np.ndarray:
    """1 se alguma categoria tiver `minimo` ou mais votos; senão 0."""
    faltando = [c for c in CATEGORIAS if c not in votos.columns]
    if faltando:
        raise ValueError(f"Colunas de anotação ausentes: {faltando}")
    return (votos[list(CATEGORIAS)].max(axis=1) >= minimo).astype(int).to_numpy()


# --------------------------------------------------------- anonimização

_RE_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_RE_PERFIL = re.compile(r"@\w+")
_RE_TELEFONE = re.compile(r"(?:\+?55\s?)?(?:\(?\d{2}\)?\s?)?9?\d{4}[-\s]?\d{4}\b")
# CPF/CNPJ/RG ou sequência longa de dígitos: não há substituição segura do
# contexto, então o exemplo é excluído.
_RE_DOCUMENTO = re.compile(
    r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b|\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b|\d{11,}"
)


def tem_documento(texto: str) -> bool:
    return bool(_RE_DOCUMENTO.search(texto))


def anonimizar(texto: str) -> str:
    """Substitui identificadores por marcadores. Ordem importa: e-mail antes de @perfil."""
    texto = _RE_URL.sub("<url>", texto)
    texto = _RE_EMAIL.sub("<email>", texto)
    texto = _RE_PERFIL.sub("<usuario>", texto)
    texto = _RE_TELEFONE.sub("<telefone>", texto)
    return texto


# ------------------------------------------------------ quase duplicatas


def chave_normalizada(texto: str) -> str:
    """Forma canônica usada SOMENTE para achar duplicatas (não para o modelo)."""
    t = unicodedata.normalize("NFKD", texto.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"<(url|email|usuario|telefone)>", " ", t)
    t = re.sub(r"^\s*rt\b", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)  # "kkkkkk" -> "kk"
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def _shingles(texto: str, k: int = 4) -> set[int]:
    if len(texto) < k:
        return {zlib.crc32(texto.encode())} if texto else set()
    return {zlib.crc32(texto[i : i + k].encode()) for i in range(len(texto) - k + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class _UniaoBusca:
    def __init__(self, n: int):
        self.pai = list(range(n))

    def achar(self, i: int) -> int:
        while self.pai[i] != i:
            self.pai[i] = self.pai[self.pai[i]]
            i = self.pai[i]
        return i

    def unir(self, a: int, b: int) -> None:
        ra, rb = self.achar(a), self.achar(b)
        if ra != rb:
            self.pai[max(ra, rb)] = min(ra, rb)


def agrupar_duplicatas(
    textos: list[str],
    limiar: float = 0.8,
    n_hashes: int = 64,
    bandas: int = 16,
    semente: int = 42,
) -> np.ndarray:
    """Devolve um id de grupo por texto.

    1) textos com a mesma chave normalizada caem no mesmo grupo;
    2) MinHash + LSH propõem pares parecidos, confirmados pelo Jaccard real
       dos 4-gramas de caracteres (>= limiar).
    """
    n = len(textos)
    uf = _UniaoBusca(n)
    chaves = [chave_normalizada(t) for t in textos]

    primeiro: dict[str, int] = {}
    for i, c in enumerate(chaves):
        if c in primeiro:
            uf.unir(primeiro[c], i)
        else:
            primeiro[c] = i

    conjuntos = [_shingles(c) for c in chaves]
    rng = np.random.default_rng(semente)
    primo = np.uint64((1 << 61) - 1)
    a = rng.integers(1, 1 << 31, n_hashes, dtype=np.uint64)
    b = rng.integers(0, 1 << 31, n_hashes, dtype=np.uint64)
    assinaturas = np.full((n, n_hashes), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, s in enumerate(conjuntos):
        if s:
            x = np.fromiter(s, dtype=np.uint64)[:, None]
            assinaturas[i] = ((a * x + b) % primo).min(axis=0)

    linhas = n_hashes // bandas
    candidatos: set[tuple[int, int]] = set()
    for banda in range(bandas):
        baldes: dict[bytes, list[int]] = {}
        bloco = assinaturas[:, banda * linhas : (banda + 1) * linhas]
        for i in range(n):
            if conjuntos[i]:
                baldes.setdefault(bloco[i].tobytes(), []).append(i)
        for membros in baldes.values():
            if 1 < len(membros) <= 200:
                for p in range(len(membros)):
                    for q in range(p + 1, len(membros)):
                        candidatos.add((membros[p], membros[q]))

    for i, j in candidatos:
        if jaccard(conjuntos[i], conjuntos[j]) >= limiar:
            uf.unir(i, j)

    raizes = np.array([uf.achar(i) for i in range(n)])
    _, grupos = np.unique(raizes, return_inverse=True)
    return grupos


# ----------------------------------------------------------------- divisão


def dividir_por_grupo(
    grupos: np.ndarray, rotulos: np.ndarray, semente: int = 42
) -> np.ndarray:
    """Divide GRUPOS (não linhas) estratificando pelo rótulo do grupo.

    Rótulo do grupo = maior rótulo entre os membros (se algum membro é tóxico,
    o grupo conta como tóxico na estratificação).
    """
    if len(grupos) != len(rotulos):
        raise ValueError("grupos e rótulos precisam ter o mesmo tamanho")
    tabela = pd.DataFrame({"g": grupos, "y": rotulos})
    por_grupo = tabela.groupby("g")["y"].max()
    ids, ys = por_grupo.index.to_numpy(), por_grupo.to_numpy()

    p_treino = PROPORCOES["treino"]
    g_treino, g_resto, _, y_resto = train_test_split(
        ids, ys, train_size=p_treino, stratify=ys, random_state=semente
    )
    p_val = PROPORCOES["validacao"] / (1 - p_treino)
    g_val, g_teste = train_test_split(
        g_resto, train_size=p_val, stratify=y_resto, random_state=semente
    )
    mapa = {g: "treino" for g in g_treino}
    mapa.update({g: "validacao" for g in g_val})
    mapa.update({g: "teste" for g in g_teste})
    return np.array([mapa[g] for g in grupos])


# ------------------------------------------------------------ pipeline


def preparar_toldbr(
    pasta_brutos: Path, pasta_processados: Path, pasta_divisoes: Path, semente: int = 42
) -> pd.DataFrame:
    """Executa o fluxo completo e devolve a tabela de contagens por classe."""
    bruto = pd.read_csv(obter_toldbr(pasta_brutos))
    bruto["id"] = np.arange(len(bruto))  # posição na versão fixada
    bruto["rotulo"] = rotulo_toxico(bruto)

    com_documento = bruto["text"].map(tem_documento)
    dados = bruto.loc[~com_documento].copy()
    dados["texto"] = dados["text"].map(anonimizar)
    vazio = dados["texto"].map(chave_normalizada).str.len() == 0
    dados = dados.loc[~vazio].copy()

    dados["grupo"] = agrupar_duplicatas(dados["texto"].tolist(), semente=semente)
    dados["particao"] = dividir_por_grupo(
        dados["grupo"].to_numpy(), dados["rotulo"].to_numpy(), semente
    )

    pasta_divisoes.mkdir(parents=True, exist_ok=True)
    # Só IDs, grupo, rótulo e partição: nenhum texto entra no Git.
    dados[["id", "grupo", "rotulo", "particao"]].to_csv(
        pasta_divisoes / "toldbr_divisao.csv", index=False
    )
    pasta_processados.mkdir(parents=True, exist_ok=True)
    for nome in PROPORCOES:
        parte = dados.loc[dados["particao"] == nome, ["id", "texto", "rotulo", "grupo"]]
        parte.to_csv(pasta_processados / f"toldbr_{nome}.csv", index=False)

    tamanhos = dados.groupby("grupo").size()
    conflitos = dados.groupby("grupo")["rotulo"].nunique()
    resumo = {
        "linhas_originais": len(bruto),
        "excluidas_documento": int(com_documento.sum()),
        "excluidas_vazias": int(vazio.sum()),
        "linhas_usadas": len(dados),
        "grupos": int(tamanhos.size),
        "grupos_com_mais_de_1": int((tamanhos > 1).sum()),
        "linhas_em_grupos_duplicados": int(tamanhos[tamanhos > 1].sum()),
        "grupos_com_rotulos_conflitantes": int((conflitos > 1).sum()),
    }
    pd.Series(resumo).to_csv(pasta_divisoes / "toldbr_resumo.csv", header=["valor"])
    contagem = pd.crosstab(dados["particao"], dados["rotulo"]).rename(
        columns={0: "nao_toxico", 1: "toxico"}
    )
    return contagem.reindex(list(PROPORCOES))
