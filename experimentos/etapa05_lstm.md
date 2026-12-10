
# Etapa 05 — LSTM em TensorFlow e PyTorch

## Objetivo

Implementar e comparar arquiteturas LSTM para
classificação binária de toxicidade textual.

## Dataset

- ToLD-Br.
- Treinamento: 14.682 comentários.
- Validação: 3.158 comentários.
- Teste: 3.157 comentários.
- Conjunto de teste preservado para avaliação final.

## Configuração experimental

- Semente: 42.
- Vocabulário: 20.000 tokens.
- Comprimento máximo: 61 tokens.
- Embedding: 128 dimensões.
- LSTM: 64 unidades.
- Dropout: 0,3.
- Batch size: 64.
- Learning rate: 0,001.
- Otimizador: Adam.
- Função de perda: entropia cruzada binária.
- Épocas: 10.
- Limiar de classificação: 0,5.
- GPU: NVIDIA Tesla T4.
- Python: 3.12.12.
- TensorFlow: 2.18.0.
- Keras: 3.7.0.
- PyTorch: 2.5.1.

## Resultados na validação

| Métrica | TensorFlow | PyTorch |
|---|---:|---:|
| Acurácia | 0,776757 | 0,808740 |
| Precisão | 0,415358 | 0,504808 |
| Recall | 0,391447 | 0,345395 |
| F1 tóxica | 0,403048 | 0,410156 |
| F1-macro | 0,632878 | 0,648011 |
| ROC-AUC | 0,708811 | 0,721832 |
| Tempo de treino (s) | 40,381865 | 21,844664 |
| Latência (ms) | 16,959064 | 0,954430 |
| Parâmetros | 2609473 | 2609729 |
| Checkpoint (bytes) | 31343607 | 10441448 |

## Linhas de código

Arquitetura TensorFlow: 56 linhas totais,
46 não vazias e não comentadas.

Arquitetura PyTorch: 75 linhas totais,
56 não vazias e não comentadas.

Os módulos compartilhados foram contabilizados
separadamente.

## Reprodução

Preparar os dados:

    python main.py preparar-dados --conjuntos toldbr

Treinar TensorFlow:

    python main.py treinar --modelo lstm-tf --epocas 10

Treinar PyTorch:

    python main.py treinar --modelo lstm-torch --epocas 10

## Compatibilidade no Google Colab

O TensorFlow exigiu cuDNN 9.3 ou superior compatível,
enquanto o PyTorch utilizou cuDNN 9.1.

A incompatibilidade foi resolvida mediante instalação
isolada da cuDNN 9.3:

    python -m pip install --no-deps --target /content/tf_cudnn93 nvidia-cudnn-cu12==9.3.0.75

Executar o TensorFlow nesse ambiente:

    LD_LIBRARY_PATH=/content/tf_cudnn93/nvidia/cudnn/lib:$LD_LIBRARY_PATH python main.py treinar --modelo lstm-tf --epocas 10

O PyTorch manteve suas dependências originais.

## Testes

Oito testes automatizados foram aprovados:

- Entrada vazia.
- Palavra desconhecida.
- Padding.
- Truncamento.
- Consistência do pipeline.
- Serialização do pipeline.
- Métricas de classificação.
- Ausência de uma classe.

Executar:

    python -m pytest testes/test_lstm.py -v

Os dois checkpoints foram recarregados com sucesso
e avaliados com comentários sintéticos.

## Limitações

Ambos os modelos apresentaram sobreajuste.

Os checkpoints correspondem à última época,
não necessariamente à melhor época de validação.

O desbalanceamento das classes e o baixo recall
limitam a identificação de comentários tóxicos.

Os modelos falharam na identificação de um insulto
explícito utilizado na demonstração sintética.

Foi realizada uma execução por framework.

As diferenças nas implementações, inicializações,
bibliotecas cuDNN e procedimentos de inferência
limitam a generalização das comparações.

Os formatos dos checkpoints não armazenam
exatamente os mesmos componentes.

## Considerações éticas

Os modelos fornecem estimativas de toxicidade
para auxiliar a revisão humana.

Não devem realizar bloqueios automáticos.

Os dados reais e o vocabulário derivado dos
comentários não devem ser publicados no repositório.

Os checkpoints podem ser regenerados pelos
procedimentos de treinamento documentados.
