# Matriz de requisitos e evidências

Os caminhos apontam para código e resultados existentes. Os experimentos das
etapas 03–08 preservam seus próprios protocolos; a LSTM da etapa 09 é uma nova
execução para a demonstração, pois o checkpoint BERT original não está neste
checkout.

| Item | Código / função | Evidência | Estado |
| --- | --- | --- | --- |
| 3.1 Perceptron, MLP e XOR | `fundamentos/perceptron_numpy.py`, `mlp_numpy.py`, `gradiente_numerico.py` | `experimentos/etapa03_gradiente_numerico.csv`, `resultados.csv` | Feito |
| 3.1 Ativações e gradiente | `fundamentos/ativacoes.py`, `treino/experimento_fundamentos.py` | `experimentos/graficos/etapa03_curvas_ativacoes.png`, `etapa03_gradiente_por_camada.png` | Feito |
| 3.2 CNN própria e MLP baseline | `modelos/cnn_tf.py`: `construir_cnn`, `construir_mlp_imagens` | `experimentos/etapa04_cnn_mlp.md`, `modelos_salvos/cnn_tf.keras` | Feito |
| 3.2 Aumento, filtros e mapas | `modelos/cnn_tf.py`: `aumentar`; `treino/treinar_cnn.py` | `experimentos/graficos/etapa04_aumento_exemplos.png`, `etapa04_filtros_conv1.png`, `etapa04_mapas_conv1.png` | Feito |
| 3.3 Pipeline de texto | `dados/pipeline_textual.py`: `PipelineTextual` | `testes/test_lstm.py`, `dados/README.md` | Feito |
| 3.3 LSTM × encoder Transformer | `modelos/lstm_tf.py`, `lstm_torch.py`, `bert.py` | `experimentos/etapa05_lstm.md`, `etapa06_bert.md`, `comparativo_modelos_textuais.csv` | Feito |
| 3.4 Zero × congelado × fine-tuning | `treino/treinar_bert.py`, `modelos/bert.py` | `experimentos/bert_*_resultado.json`, `etapa06_bert.md` | Feito |
| 3.4 Embeddings e duplicatas | `modelos/embeddings.py`, `experimento_embeddings.py` | `experimentos/embeddings/`, `experimentos/graficos/embeddings_pca.png` | Feito |
| 3.4 TensorFlow × PyTorch | `treino/treinar_lstm.py`, `modelos/lstm_tf.py`, `lstm_torch.py` | `experimentos/comparativo_lstm.csv`, `etapa05_lstm.md` | Feito |
| 3.5 Métricas, ROC e limiares | `avaliacao/metricas.py`, `metricas_textuais.py`, `limiares.py` | `experimentos/etapa08/*_metricas_teste.json`, `limiares_moderacao.json` | Feito |
| 3.5 Interpretação e erros | `avaliacao/interpretacao_imagem.py`, `interpretacao_texto.py` | `experimentos/etapa08/ANALISE_INTERPRETACOES.md`, gráficos de Grad-CAM | Feito |
| 3.5 Viés, ética e Model Card | `avaliacao/vies.py`, `MODEL_CARD.md` | `experimentos/etapa08/ANALISE_AUDITORIA.md`, `relatorios/relatorio_tecnico.pdf` | Feito |
| Tema 5: inferência e fila humana | `dominio/fluxo_moderacao.py`, `fila_revisao.py`, `main.py` | `testes/test_fluxo_etapa09.py`; CLI `demonstrar`, `fila listar`, `fila decidir` | Feito |
| Transversal: quatro componentes | `testes/test_fundamentos.py`, `test_cnn.py`, `test_lstm.py`, `test_metricas.py` e outros | `python -m pytest testes -q`; bordas vazia, dimensão e classe ausente | Feito |
| Entrega: quatro produtos | `README.md`, `requirements.txt`, `testes/`, `relatorios/` | PDFs de experimentos e técnico, script de regeneração | Feito |

## Regras de comparação

ToLD-Br: 14.682/3.158/3.157 em treino/validação/teste. CIFAR-10:
45.000/5.000/10.000. Seed 42. O teste final é separado da calibração.
As latências de laboratório incluem somente o procedimento documentado em cada
experimento. A reprodução de métricas com tolerância de ±1 ponto percentual
depende do mesmo ambiente e dos artefatos originais; o checkpoint BERT histórico
não está disponível localmente. Sua ausência é declarada nos relatórios.
