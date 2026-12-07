"""Semente única para os experimentos reproduzíveis do projeto."""

import importlib.util
import random

import numpy as np

SEMENTE_PADRAO = 42


def fixar_semente(semente: int = SEMENTE_PADRAO) -> dict[str, bool]:
    """Fixa as bibliotecas instaladas e informa quais frameworks foram encontrados."""
    random.seed(semente)
    np.random.seed(semente)
    presentes = {"random": True, "numpy": True, "tensorflow": False, "torch": False}

    if importlib.util.find_spec("tensorflow") is not None:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(semente)
        tf.config.experimental.enable_op_determinism()
        presentes["tensorflow"] = True

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(semente)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(semente)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        presentes["torch"] = True

    return presentes
