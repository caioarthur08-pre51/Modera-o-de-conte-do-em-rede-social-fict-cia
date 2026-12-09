# Modelos exportados

O PDF exige pesos finais **ou** um script capaz de regenerá-los. Os checkpoints são ignorados pelo Git; cada modelo tem um comando de regeneração com semente, dados e hiperparâmetros fixos:

| Arquivo | Regenerar com | Metadados |
| --- | --- | --- |
| `cnn_tf.keras` | `python main.py preparar-dados --conjuntos cifar10` e `python main.py treinar --modelo cnn` | `cnn_tf_info.json` (versão, limiar, execução de origem, F1 de validação) |

Se o tamanho permitir, um artefato final poderá ser incluído explicitamente, com a origem documentada.
