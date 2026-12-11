"""Fila local: guarda apenas metadados, nunca o comentário ou a imagem."""

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


PADRAO = Path(__file__).resolve().parents[1] / "dados" / "locais" / "fila.sqlite3"


def caminho_fila() -> Path:
    return Path(os.environ.get("MODERACAO_FILA_DB", PADRAO))


def _conectar(caminho: Path | None = None):
    destino = Path(caminho or caminho_fila())
    destino.parent.mkdir(parents=True, exist_ok=True)
    conexao = sqlite3.connect(destino)
    conexao.row_factory = sqlite3.Row
    conexao.execute("""CREATE TABLE IF NOT EXISTS casos (
        id TEXT PRIMARY KEY, tipo TEXT NOT NULL, probabilidade REAL NOT NULL,
        motivo TEXT NOT NULL, estado TEXT NOT NULL DEFAULT 'pendente',
        decisao TEXT, criado_em TEXT NOT NULL, decidido_em TEXT
    )""")
    return conexao


def adicionar(tipo: str, probabilidade: float, motivo: str, caminho: Path | None = None) -> str:
    if tipo not in {"texto", "imagem"} or not 0 <= probabilidade <= 1:
        raise ValueError("Tipo ou probabilidade inválidos.")
    identificador = uuid4().hex[:12]
    with closing(_conectar(caminho)) as db, db:
        db.execute(
            "INSERT INTO casos (id,tipo,probabilidade,motivo,criado_em) VALUES (?,?,?,?,?)",
            (identificador, tipo, probabilidade, motivo, datetime.now(timezone.utc).isoformat()),
        )
    return identificador


def listar(caminho: Path | None = None, estado: str = "pendente") -> list[dict]:
    if estado not in {"pendente", "resolvido", "todos"}:
        raise ValueError("Estado inválido.")
    with closing(_conectar(caminho)) as db, db:
        if estado == "todos":
            linhas = db.execute("SELECT * FROM casos ORDER BY criado_em, id").fetchall()
        else:
            linhas = db.execute(
                "SELECT * FROM casos WHERE estado=? ORDER BY criado_em, id", (estado,)
            ).fetchall()
    return [dict(linha) for linha in linhas]


def decidir(identificador: str, decisao: str, caminho: Path | None = None) -> bool:
    if decisao not in {"liberar", "restringir"}:
        raise ValueError("Decisão deve ser liberar ou restringir.")
    with closing(_conectar(caminho)) as db, db:
        cursor = db.execute(
            "UPDATE casos SET estado='resolvido', decisao=?, decidido_em=? "
            "WHERE id=? AND estado='pendente'",
            (decisao, datetime.now(timezone.utc).isoformat(), identificador),
        )
    return cursor.rowcount == 1
