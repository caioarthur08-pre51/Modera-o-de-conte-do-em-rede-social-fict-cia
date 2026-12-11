# Modelos exportados

O PDF exige pesos finais **ou** um script capaz de regenerá-los. A melhor CNN da etapa 04 na validação foi incluída no Git (2,7 MB); os demais checkpoints continuam ignorados. O script usa semente, dados e hiperparâmetros documentados:

| Arquivo | Regenerar com | Metadados |
| --- | --- | --- |
| `cnn_tf.keras` | `python main.py preparar-dados --conjuntos cifar10` e `python main.py treinar --modelo cnn` | `cnn_tf_info.json` (versão, limiar, execução de origem, F1 de validação) |

Origem: CIFAR-10, divisão estratificada da etapa 02, treino em Colab com GPU T4, Python 3.12.12, TensorFlow 2.18.0, Keras 3.7.0 e NumPy 1.26.4, semente 42. O modelo escolhido foi `cnn_sem_aumento` (F1 macro de validação 0,8323). O teste oficial continua reservado para a avaliação final.
# Demonstração da etapa 09

O checkpoint `lstm_tf.keras` e o vocabulário `pipeline_lstm.json` são gerados
localmente e ignorados pelo Git. Para recriá-los junto com os limiares de
validação, execute `python main.py preparar-dados --conjuntos toldbr` e
`python -m treino.treinar_demo_etapa09`. A reconstrução não altera os
resultados históricos das etapas 05–08. O arquivo de limiares inclui o SHA-256
do checkpoint; se o modelo mudar, a CLI exige recalibração.
