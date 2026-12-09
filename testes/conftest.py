"""Executa os testes a partir da raiz do projeto, sem instalar o pacote."""

import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
os.chdir(RAIZ)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
