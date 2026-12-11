
# Etapa 06 — Transfer Learning com BERTimbau

## 1. Objetivo

Investigar o desempenho de diferentes estratégias de
treinamento de um modelo Transformer para classificação
binária de toxicidade em comentários em português.

## 2. Modelo utilizado

- Modelo: BERTimbau Base.
- Origem: neuralmind/bert-base-portuguese-cased.
- Plataforma: Hugging Face.
- Licença informada: MIT.
- Revisão: 94d69c95f98f7d5b2a8700c420230ae10def0baa.
- Framework: PyTorch.
- Biblioteca Transformers: 4.46.3.
- Parâmetros totais: 108.924.674.
- Vocabulário: 29.794 tokens.

## 3. Dados

Foi utilizado o conjunto público ToLD-Br, com
tratamento e anonimização definidos na etapa 02.

Divisões:

- Treinamento: 14.682 amostras.
- Validação: 3.158 amostras.
- Teste: 3.157 amostras.

A validação possui 2.550 comentários não tóxicos
e 608 comentários tóxicos.

O conjunto de teste não foi utilizado para seleção
de modelos ou ajuste de limiares nesta etapa.

## 4. Configuração experimental

- Semente: 42.
- Épocas: 3.
- Batch size: 16.
- Comprimento máximo: 128 tokens.
- Otimizador: AdamW.
- Weight decay: 0,01.
- Gradient clipping: 1,0.
- GPU: NVIDIA Tesla T4.
- Precisão mista durante treinamento e validação.
- Limiar comparativo inicial: 0,50.

## 5. Estratégias

### Inicialização aleatória

Arquitetura BERT inicializada sem pesos pré-treinados.

- Learning rate: 0,0001.
- Parâmetros treináveis: 108.924.674.

### Encoder congelado

Utilização dos pesos pré-treinados com congelamento
do encoder e treinamento da camada classificadora.

- Learning rate: 0,001.
- Parâmetros treináveis: 1.538.

### Fine-tuning parcial

Utilização dos pesos pré-treinados com descongelamento
das duas últimas camadas do encoder e treinamento
da camada classificadora.

- Learning rate: 0,00002.
- Parâmetros treináveis: 14.177.282.

As estratégias utilizaram as mesmas divisões de dados,
quantidade de épocas e tamanho de lote, mas taxas de
aprendizagem específicas.

## 6. Resultados na validação

Limiar de classificação: 0,50.

| Modelo | Acurácia | Precisão | Recall | F1 tóxica | F1 macro | AUC |
|---|---:|---:|---:|---:|---:|---:|
| LSTM TensorFlow | 0,7768 | 0,4154 | 0,3914 | 0,4030 | 0,6329 | 0,7088 |
| LSTM PyTorch | 0,8087 | 0,5048 | 0,3454 | 0,4102 | 0,6480 | 0,7218 |
| BERT aleatório | 0,8075 | 0,0000 | 0,0000 | 0,0000 | 0,4467 | 0,5057 |
| BERT congelado | 0,8258 | 0,6074 | 0,2697 | 0,3736 | 0,6362 | 0,7928 |
| BERT fine-tuning | 0,8496 | 0,6349 | 0,5148 | 0,5686 | 0,7387 | 0,8453 |

O modelo com inicialização aleatória apresentou
comportamento equivalente ao classificador majoritário
no limiar de 0,50, não identificando exemplos tóxicos.

O fine-tuning parcial apresentou o maior F1 da classe
tóxica entre os cinco modelos avaliados.

## 7. Custo computacional

| Modelo | Treinamento (s) | Latência (ms) |
|---|---:|---:|
| LSTM TensorFlow | 40,3819 | 16,9591 |
| LSTM PyTorch | 21,8447 | 0,9544 |
| BERT aleatório | 405,0714 | 11,1738 |
| BERT congelado | 115,2162 | 11,3625 |
| BERT fine-tuning | 157,4413 | 11,3029 |

A latência representa inferência de uma amostra com
o modelo previamente carregado e entrada preparada.

Não inclui download, carregamento do checkpoint
ou tokenização do texto.

Os tempos correspondem ao ambiente experimental
utilizado e não constituem benchmarks universais.

Os checkpoints BERT possuem aproximadamente
416 MiB cada.

## 8. Análise dos limiares

Foram avaliados 19 limiares entre 0,05 e 0,95,
com incremento de 0,05.

O critério de seleção foi o F1 da classe tóxica
na validação.

| Métrica | Limiar 0,50 | Limiar 0,35 |
|---|---:|---:|
| Acurácia | 0,8496 | 0,8322 |
| Precisão | 0,6349 | 0,5596 |
| Recall | 0,5148 | 0,6020 |
| F1 tóxica | 0,5686 | 0,5800 |
| F1 macro | 0,7387 | 0,7376 |

Matriz de confusão no limiar 0,35:

- Verdadeiros negativos: 2.262.
- Falsos positivos: 288.
- Falsos negativos: 242.
- Verdadeiros positivos: 366.

A redução do limiar permitiu identificar 53 comentários
tóxicos adicionais, com aumento de 108 falsos positivos.

O limiar de 0,35 foi selecionado para a demonstração
do modelo fine-tuning.

Esses resultados são de validação e não representam
uma estimativa independente de desempenho em teste.

## 9. Curvas ROC

AUC após recarregamento dos checkpoints:

- LSTM TensorFlow: 0,7088.
- LSTM PyTorch: 0,7218.
- BERT aleatório: 0,5465.
- BERT congelado: 0,7927.
- BERT fine-tuning: 0,8453.

A avaliação complementar do BERT foi realizada em FP32.

A diferença observada na AUC do modelo aleatório pode
estar associada à sensibilidade numérica de previsões
muito próximas, hipótese que não foi verificada
isoladamente.

Os resultados originais foram preservados.

## 10. Demonstração com exemplos sintéticos

O modelo fine-tuning apresentou:

- Comentário gentil: probabilidade estimada 0,0156.
- Insulto explícito: probabilidade estimada 0,6068.
- Comentário crítico: probabilidade estimada 0,2007.

O sistema recomenda revisão humana para comentários
sinalizados, sem realizar bloqueio automático.

Entradas vazias são rejeitadas na demonstração.

## 11. Testes

Foram aprovados 11 testes automatizados específicos
do BERT e 8 testes relacionados às LSTMs.

Os cinco checkpoints foram recarregados e utilizados
em inferências com exemplos sintéticos.

## 12. Limitações

- Utilização de uma única semente experimental.
- Orçamento limitado a três épocas para BERT.
- Ausência de comprovação de convergência.
- Desbalanceamento entre as classes.
- Taxas de aprendizagem diferentes entre estratégias.
- Orçamentos distintos entre LSTM e BERT.
- Seleção do limiar na mesma validação usada
  para comparação dos modelos.
- Ausência de avaliação de calibração probabilística.
- Possibilidade de vieses linguísticos e sociais.
- Necessidade de avaliação independente no teste.

## 13. Conclusão

O BERTimbau com fine-tuning parcial apresentou o
melhor F1 da classe tóxica nas condições experimentais
avaliadas.

A utilização de conhecimento pré-treinado e a
adaptação parcial do encoder mostraram resultados
promissores para a tarefa.

O modelo deve ser utilizado como apoio à moderação
humana, considerando suas limitações e a possibilidade
de erros de classificação.


## 14. Validação integrada do repositório

A suíte completa de testes automatizados foi executada
após a integração das etapas 05 e 06.

- Total de testes: 68.
- Testes aprovados: 68.
- Testes com falhas: 0.
- Tempo de execução: 37,48 segundos.
- Pytest: 8.3.4.
- Python: 3.12.12.

Não foram detectadas regressões nas funcionalidades
cobertas pelos testes das etapas anteriores.
