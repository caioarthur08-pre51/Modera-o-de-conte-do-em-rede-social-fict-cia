# Arguição individual: repertório comum aos quatro integrantes

O professor prevê 8 minutos de perguntas, sorteia quem responde e exige que
todos respondam ao menos uma. As três cores organizam somente os 12 minutos
iniciais; não distribuem nem limitam o domínio do código. Abrir os arquivos
abaixo no editor antes de começar. Responder mostrando a função real e o
resultado observado, sem prometer desempenho de produção.

| Pergunta provável | Resposta curta e evidência |
| --- | --- |
| Por que o perceptron não resolve XOR? | A fronteira é linear; no experimento, 50% no XOR de quatro pontos. A MLP 2–4–1 obteve 100%. `fundamentos/perceptron_numpy.py:55` e `fundamentos/mlp_numpy.py:63`. |
| Onde está o gradiente oculto da MLP? | `fundamentos/mlp_numpy.py:85–101`: `dA = dZ @ W.T`, seguido da derivada da ativação. `fundamentos/gradiente_numerico.py:21–46` verificou erro relativo máximo 1,3×10⁻⁹. |
| O que muda ao trocar sigmoide por ReLU? | Em `fundamentos/ativacoes.py:24–54`, sigmoide pode saturar; ReLU preserva derivada 1 para z positivo, mas zera para negativo. Na validação de bots, F1 macro 0,9225 versus 0,9296; não é prova de superioridade universal. |
| Quantos parâmetros tem a primeira Conv2D? | `modelos/cnn_tf.py:70–90`: 3×3×3×32+32=896. A primeira Dense da MLP de pixels tem 3.072×128+128=393.344 (`cnn_tf.py:92–106`). |
| E sem padding? | A primeira convolução 3×3, stride 1, em 32×32 produziria 30×30 antes do pooling. `modelos/cnn_tf.py:75`. |
| Por que LSTM e atenção? | `modelos/lstm_tf.py:8–56`: portões preservam estado por mais passos que RNN simples; BERT usa atenção entre tokens para captar dependências distantes. F1 tóxica val.: LSTM TF 0,4030, BERT ajustado 0,5686. |
| Por que congelar o encoder? | `modelos/bert.py:66–77`: reduz parâmetros treináveis a 1.538 na cabeça; fine-tuning parcial libera as duas últimas camadas. Taxa de aprendizagem alta pode desorganizar pesos pré-treinados. |
| Por que acurácia engana? | Só 611/3.157 textos de teste são tóxicos. A matriz BERT é [[2274,272],[235,376]]: 272 falsos positivos e 235 falsos negativos. `MODEL_CARD.md:105–151`; `avaliacao/metricas.py:84`. |
| Onde aparece interpretação de imagem? | `avaliacao/interpretacao_imagem.py:7` implementa Grad-CAM. O gráfico `experimentos/graficos/etapa08_cnn_gradcam.png` destaca regiões associadas ao escore em acerto e erro; não prova causalidade. |
| Como foi auditado viés? | `MODEL_CARD.md:226–259`: 48 frases sintéticas, 24 pares. Cinco de seis exemplos tóxicos em cada subgrupo de gênero citado foram perdidos; amostra pequena não permite extrapolação. |
| Por que não há bloqueio automático de texto? | `avaliacao/limiares.py:9–103` exige precisão de 90% e ao menos 30 sinalizados; a meta não foi atingida. `dominio/fluxo_moderacao.py:61–63` só libera ou revisa. |
| Por que o BERT não roda na demo? | O checkpoint original da etapa 08 não está no checkout. `treino/treinar_demo_etapa09.py:26` gera uma nova LSTM com calibração própria; F1 tóxica de teste 0,5100. Não atribuir a ela o F1 0,5973 do BERT. |
| Como alterar uma camada/hiperparâmetro ao vivo? | Mostrar `modelos/cnn_tf.py:70` (dropout) ou `modelos/lstm_tf.py:8` (unidades LSTM). Explicar que a mudança exige novo treino e calibração; não editar pesos carregados esperando efeito válido imediato. |
| Como a fila protege o conteúdo? | `dominio/fila_revisao.py:18–29` define apenas colunas de metadados; `:56–66` resolve caso pendente uma vez. Não guarda texto nem imagem. |
| Qual arquitetura para 10 milhões/dia? | Média ≈115,7/s; picos maiores. Comparativo T4 não inclui tokenização nem rede. Propor triagem em camadas, BERT em casos ambíguos e humano para decisões sensíveis; medir carga real antes de dimensionar. `relatorios/relatorio_tecnico.pdf`, página 10. |

## Ensaio rápido

1. Cada integrante abre um arquivo que não desenvolveu e explica entrada,
   saída, caso de borda e evidência de teste.
2. Cada integrante localiza um limiar no JSON e confirma o SHA do checkpoint.
3. Todos praticam `demonstrar`, `fila listar` e `fila decidir` com o ambiente
   preparado e exemplos sintéticos.
4. Cronometrem as três falas de cerca de 200 segundos; reservem pausas para a
   CLI e a navegação até completar 5+7 minutos antes da arguição de 8 minutos.
