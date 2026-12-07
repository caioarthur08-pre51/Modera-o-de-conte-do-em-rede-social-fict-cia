"""Categorias da política fictícia de imagens; nenhuma classe é nociva."""

CLASSES_CIFAR10 = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CLASSES_PERMITIDAS = frozenset({"bird", "cat", "dog"})


def rotulo_da_imagem(classe_cifar10: str) -> str:
    """Traduz a classe original para a política da plataforma."""
    if classe_cifar10 not in CLASSES_CIFAR10:
        raise ValueError(f"Classe CIFAR-10 desconhecida: {classe_cifar10}")
    return "permitida" if classe_cifar10 in CLASSES_PERMITIDAS else "fora_da_politica"
