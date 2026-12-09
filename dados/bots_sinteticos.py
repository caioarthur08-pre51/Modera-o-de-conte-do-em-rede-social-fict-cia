"""Contas fictícias para o perceptron e a MLP (item 3.1).

Como o rótulo "bot" foi criado
------------------------------
O rótulo vem do PRÓPRIO gerador: primeiro sorteamos se a conta é bot
(probabilidade `PROPORCAO_BOTS`) e depois sorteamos os atributos da
distribuição daquela classe. Não existe regra do tipo "posts > X => bot".

Para não virar um problema trivial, há sobreposição proposital:
- as distribuições das duas classes se cruzam (caudas largas);
- 15% dos humanos são "contas muito ativas" (postam muito e com links);
- 15% dos bots são "bots disfarçados" (atributos parecidos com humanos).

Logo, nenhum separador consegue 100%: o teto de acerto é limitado pela
sobreposição. Isso deixa a comparação de ativações informativa.

Atributos:
    posts_por_hora, idade_conta_dias, seguidores, proporcao_links (0..1)

Divisão 70/15/15 estratificada ANTES de qualquer estatística de escala;
média e desvio são calculados apenas no treino (`ajustar_escala`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

N_CONTAS = 6000
PROPORCAO_BOTS = 0.35
PROPORCAO_ATIPICOS = 0.15
ATRIBUTOS = ("posts_por_hora", "idade_conta_dias", "seguidores", "proporcao_links")
VERSAO_GERADOR = "bots-v1"


def _amostrar(rng: np.random.Generator, n: int, perfil: str) -> np.ndarray:
    """Sorteia os 4 atributos de `n` contas de um perfil."""
    if perfil == "humano":
        posts = rng.lognormal(np.log(0.4), 0.9, n)
        idade = rng.gamma(2.0, 700.0, n)
        seguidores = rng.lognormal(5.5, 1.4, n)
        links = rng.beta(2.0, 8.0, n)
    elif perfil == "humano_muito_ativo":
        posts = rng.lognormal(np.log(2.0), 0.7, n)
        idade = rng.gamma(2.0, 500.0, n)
        seguidores = rng.lognormal(6.5, 1.3, n)
        links = rng.beta(4.0, 5.0, n)
    elif perfil == "bot":
        posts = rng.lognormal(np.log(3.0), 0.8, n)
        idade = rng.gamma(1.5, 120.0, n)
        seguidores = rng.lognormal(3.8, 1.3, n)
        links = rng.beta(5.0, 3.0, n)
    elif perfil == "bot_disfarcado":
        posts = rng.lognormal(np.log(0.8), 0.8, n)
        idade = rng.gamma(2.0, 400.0, n)
        seguidores = rng.lognormal(5.0, 1.3, n)
        links = rng.beta(3.0, 6.0, n)
    else:
        raise ValueError(f"Perfil desconhecido: {perfil}")
    return np.column_stack([posts, idade, np.round(seguidores), links])


def gerar_contas(n: int = N_CONTAS, semente: int = 42) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n deve ser positivo")
    rng = np.random.default_rng(semente)
    bot = rng.random(n) < PROPORCAO_BOTS
    atipico = rng.random(n) < PROPORCAO_ATIPICOS
    perfis = np.where(
        bot,
        np.where(atipico, "bot_disfarcado", "bot"),
        np.where(atipico, "humano_muito_ativo", "humano"),
    )
    x = np.empty((n, len(ATRIBUTOS)))
    for perfil in np.unique(perfis):
        m = perfis == perfil
        x[m] = _amostrar(rng, int(m.sum()), perfil)
    tabela = pd.DataFrame(x, columns=list(ATRIBUTOS))
    tabela.insert(0, "id", np.arange(n))
    tabela["perfil_gerador"] = perfis  # só para análise; NÃO é atributo de entrada
    tabela["bot"] = bot.astype(int)
    return tabela


def dividir(tabela: pd.DataFrame, semente: int = 42) -> pd.Series:
    """Partição por conta: 70% treino, 15% validação, 15% teste (estratificado)."""
    ids, y = tabela["id"].to_numpy(), tabela["bot"].to_numpy()
    treino, resto, _, y_resto = train_test_split(
        ids, y, train_size=0.70, stratify=y, random_state=semente
    )
    val, teste = train_test_split(
        resto, train_size=0.5, stratify=y_resto, random_state=semente
    )
    mapa = {**{i: "treino" for i in treino}, **{i: "validacao" for i in val}, **{i: "teste" for i in teste}}
    return tabela["id"].map(mapa).rename("particao")


def transformar(tabela: pd.DataFrame) -> np.ndarray:
    """Transformação fixa (sem parâmetros aprendidos): log nas contagens."""
    x = np.array(tabela[list(ATRIBUTOS)], dtype=float, copy=True)
    x[:, 0] = np.log1p(x[:, 0])
    x[:, 1] = np.log1p(x[:, 1])
    x[:, 2] = np.log1p(x[:, 2])
    return x


def ajustar_escala(x_treino: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Média e desvio calculados SOMENTE no treino."""
    if x_treino.ndim != 2 or len(x_treino) == 0:
        raise ValueError("x_treino deve ser uma matriz 2D não vazia")
    desvio = x_treino.std(axis=0)
    return x_treino.mean(axis=0), np.where(desvio == 0, 1.0, desvio)


def preparar_bots(pasta_processados: Path, pasta_divisoes: Path, semente: int = 42) -> pd.DataFrame:
    tabela = gerar_contas(semente=semente)
    tabela["particao"] = dividir(tabela, semente)
    pasta_processados.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(pasta_processados / "bots.csv", index=False)
    pasta_divisoes.mkdir(parents=True, exist_ok=True)
    tabela[["id", "bot", "particao"]].to_csv(pasta_divisoes / "bots_divisao.csv", index=False)
    return contagens_bots(tabela)


def contagens_bots(tabela: pd.DataFrame) -> pd.DataFrame:
    c = pd.crosstab(tabela["particao"], tabela["bot"]).rename(columns={0: "humano", 1: "bot"})
    return c.reindex(["treino", "validacao", "teste"])


def carregar_bots(pasta_processados: Path, semente: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Devolve (x padronizado, y) por partição, com escala ajustada no treino.

    Se `bots.csv` não existir, regenera com a mesma semente.
    """
    arquivo = pasta_processados / "bots.csv"
    if arquivo.exists():
        tabela = pd.read_csv(arquivo)
    else:
        tabela = gerar_contas(semente=semente)
        tabela["particao"] = dividir(tabela, semente)
    x = transformar(tabela)
    y = tabela["bot"].to_numpy()
    p = tabela["particao"].to_numpy()
    media, desvio = ajustar_escala(x[p == "treino"])
    return {nome: ((x[p == nome] - media) / desvio, y[p == nome]) for nome in ("treino", "validacao", "teste")}
