# Etapa 04 — CNN × MLP (validação)

Protocolo: Adam 0.001, lote 128, até 20 épocas, parada antecipada (paciência 3), pesos de classe, semente 42.

| Execução | Parâmetros | Épocas | Tempo treino (s) | Latência (ms/img) | Acurácia | Precisão (permitida) | Recall (permitida) | F1 macro | AUC |
|---|---|---|---|---|---|---|---|---|---|
| cnn_sem_aumento | 224,449 | 12 | 65.2 | 0.187 | 0.8586 | 0.7610 | 0.7707 | 0.8323 | 0.9313 |
| mlp_sem_aumento | 401,665 | 11 | 40.1 | 0.153 | 0.6836 | 0.4833 | 0.7907 | 0.6691 | 0.7907 |
| cnn_com_aumento | 224,449 | 12 | 181.4 | 0.240 | 0.8536 | 0.7246 | 0.8260 | 0.8321 | 0.9268 |

Exemplos novos (2 fotos em `dados/amostras/imagens/`): confiança média 0.887 × 0.881 na validação. Detalhe em `experimentos/etapa04_exemplos_demo.csv`.
