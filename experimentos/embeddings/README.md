# Etapa 07 — Embeddings e comentários quase duplicados

## 1. Objetivo

Identificar comentários semanticamente próximos que possam
indicar repetição de conteúdo, oferecendo candidatos para
análise humana, sem bloqueio automático ou atribuição de autoria.

## 2. Metodologia

Foi utilizado o BERTimbau Base com fine-tuning parcial,
selecionado na etapa 06 com base no desempenho de validação.

Os embeddings foram extraídos da última camada do encoder,
utilizando mean pooling sobre os tokens válidos, incluindo
CLS e SEP e excluindo os tokens de preenchimento.

Cada comentário foi representado por um vetor de 768 dimensões,
normalizado pela norma L2. A comparação foi realizada por
similaridade cosseno.

O modelo permaneceu em modo de avaliação, sem atualização
dos parâmetros durante a extração.

## 3. Indexação

- Partição: treino.
- Comentários indexados: 14.682.
- Dimensionalidade: 768.
- Tipo numérico: float32.
- Tempo observado de geração: 92,75 segundos.
- Tamanho do índice: 39,99 MiB.
- Dispositivo: NVIDIA Tesla T4.

O índice contém vetores, identificadores e rótulos.
Não contém os textos originais e permanece fora do Git.

A partição de teste não foi utilizada na indexação,
calibração ou projeção PCA.

## 4. Calibração do limiar

Foram elaborados 40 pares exclusivamente sintéticos:

- 20 pares semanticamente semelhantes;
- 10 pares de assuntos diferentes;
- 10 pares negativos difíceis, com temas semelhantes,
  mas sentidos distintos ou opostos.

O limiar foi selecionado por maximização do F1-score,
priorizando maior precisão e maior limiar em caso de empate.

### Resultados

| Métrica | Resultado |
|---|---:|
| Limiar de similaridade | 0,855 |
| Precisão | 66,67% |
| Recall | 100% |
| F1-score | 80% |
| Acurácia | 75% |
| Verdadeiros positivos | 20 |
| Verdadeiros negativos | 10 |
| Falsos positivos | 10 |
| Falsos negativos | 0 |

Essas métricas correspondem ao conjunto sintético utilizado
na calibração, não a uma avaliação independente.

O limiar de similaridade não deve ser confundido com
o limiar de classificação de toxicidade da etapa 06.

## 5. Análise dos erros

O modelo apresentou dificuldades para distinguir frases
com vocabulário semelhante, mas sentidos opostos.

Exemplos de falsos positivos:

| Texto A | Texto B | Similaridade |
|---|---|---:|
| O preço do produto aumentou. | O preço do produto diminuiu. | 0,9844 |
| A escola terá aula amanhã. | A escola não terá aula amanhã. | 0,9687 |
| Concordo com essa proposta. | Não concordo com essa proposta. | 0,9478 |

Os dez negativos difíceis foram classificados como semelhantes.

Esse comportamento evidencia que similaridade vetorial
não garante equivalência semântica.

O BERTimbau utilizado foi ajustado para classificação
de toxicidade, e não especificamente para comparação
semântica de sentenças.

## 6. Projeção PCA

Foi selecionada uma amostra estratificada de 2.000
comentários da partição de treino, com seed 42.

- Não tóxicos: 1.613.
- Tóxicos: 387.
- Variância explicada pela PC1: 12,07%.
- Variância explicada pela PC2: 10,42%.
- Variância explicada acumulada: 22,49%.

![Projeção PCA](../graficos/embeddings_pca.png)

A projeção bidimensional é exploratória e não preserva
integralmente as distâncias do espaço original.

## 7. Interface de busca

A classe BuscadorSimilares disponibiliza o método
buscar_similares(texto, k), que retorna candidatos
ordenados por similaridade cosseno.

Cada resultado contém:

- Identificador do candidato;
- Similaridade cosseno;
- Indicação de alcance do limiar;
- Encaminhamento para revisão humana.

A consulta ao índice de treino apresentou tempo
observado de 28,52 ms em uma execução.

Esse valor não representa uma média de benchmark.

## 8. Demonstração sintética

Consulta: O parque vai abrir no domingo.

| Candidato | Similaridade | Acima do limiar |
|---|---:|---|
| O parque estará aberto no domingo. | 0,9620 | Sim |
| O parque estará fechado no domingo. | 0,9441 | Sim |
| O parque funcionará normalmente no domingo. | 0,9133 | Sim |
| O aeroporto inaugurou um novo terminal. | 0,7759 | Não |
| A biblioteca recebeu novos livros. | 0,7698 | Não |

A demonstração evidencia tanto acertos quanto limitações
do modelo em exemplos diferentes dos pares de calibração.

## 9. Reprodução

Executar os comandos a partir da raiz do repositório.

Instalar as dependências:

    pip install -r requirements.txt

Preparar os dados:

    python main.py preparar-dados --conjuntos toldbr

Disponibilizar o checkpoint da etapa 06 em:

    modelos_salvos/bert_fine_tuning.pt

SHA-256 do checkpoint utilizado:

    f5e273eecb1ccce09d4b19005c89e1ab902550211e6940334756d23cdf772b2a

O checkpoint não está versionado devido ao tamanho.
A reprodução exata depende do checkpoint original.

Gerar o índice privado:

    python -m modelos.gerar_indice_embeddings

Reproduzir a calibração e o PCA:

    python -m modelos.experimento_embeddings

Executar a demonstração sintética:

    python -m modelos.demo_embeddings --indice sintetico --texto "O parque vai abrir no domingo." --k 5

Consultar o índice de treino sem exibir textos reais:

    python -m modelos.demo_embeddings --indice treino --texto "O parque vai abrir no domingo." --k 5

Executar os testes unitários:

    python -m pytest testes/test_embeddings.py -q

A reprodução experimental confirmou o mesmo limiar,
a mesma matriz de confusão e o mesmo F1-score.

Pequenas diferenças numéricas podem ocorrer entre
dispositivos e versões de bibliotecas.

## 10. Arquivos

- modelos/embeddings.py
- modelos/gerar_indice_embeddings.py
- modelos/experimento_embeddings.py
- modelos/demo_embeddings.py
- testes/test_embeddings.py
- experimentos/embeddings/pares_validacao_sinteticos.csv
- experimentos/embeddings/resultados_pares_sinteticos.csv
- experimentos/embeddings/calibracao_limiares.csv
- experimentos/embeddings/limiar_similaridade.json
- experimentos/embeddings/pca_info.json
- experimentos/embeddings/registro_etapa07.json
- experimentos/graficos/embeddings_pca.png

## 11. Limitações e considerações éticas

A proximidade entre embeddings não comprova autoria comum,
toxicidade ou existência de campanhas coordenadas.

A calibração sintética possui tamanho reduzido e não permite
estimar diretamente o desempenho em comentários reais.

Os resultados são destinados à revisão humana, sem bloqueio
automático, punição ou atribuição de responsabilidade.

Não são publicados textos reais, checkpoints ou índices
privados derivados dos comentários originais.

## 12. Declaração de uso de inteligência artificial

O ChatGPT foi utilizado como ferramenta de apoio na elaboração
e modularização do código, depuração, interpretação dos
resultados, criação de exemplos sintéticos e documentação.

Os códigos foram executados no Google Colab pela integrante
responsável, e os resultados apresentados foram obtidos
nas execuções realizadas durante o desenvolvimento da etapa.

## 13. Validação final

A suíte completa apresentou 85 testes aprovados em 22,95 segundos na CPU, incluindo os 17 testes da etapa 07.

A execução na GPU apresentou quatro falhas na CNN devido à incompatibilidade entre cuDNN 9.1 e 9.3 no ambiente do Colab.
