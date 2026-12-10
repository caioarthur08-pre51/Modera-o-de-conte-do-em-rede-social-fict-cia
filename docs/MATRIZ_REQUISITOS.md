# Matriz de requisitos e evidências

Os itens das etapas 03 e 04 abaixo apontam para código e resultados efetivamente executados; os itens seguintes continuam planejados. As divisões de dados da etapa 02 estão documentadas em `dados/README.md` e `dados/divisoes/`. O `main.py` apenas orquestra.

| Item | Requisito verificável | Módulo / função planejada | Experimento e evidência | Estado |
| --- | --- | --- | --- | --- |
| 3.1 | Perceptron e MLP com forward, retropropagação e gradiente em NumPy | `Perceptron.forward/gradientes/passo`, `MLP.forward/backward/passo` (`fundamentos/`); `gradiente_numerico.erro_relativo_maximo` | `treino/experimento_fundamentos.py`: XOR (perceptron 50%, MLP 100%, `graficos/etapa03_xor_fronteiras.png`), gradiente numérico (erro máx. 1,3e-9 < 1e-6) | Feito (etapa 03) |
| 3.1 | Sigmoide, tanh e ReLU; curvas por época e gradiente que desaparece | `fundamentos/ativacoes.py`; `experimento_ativacoes`, `experimento_gradiente_profundo` | `graficos/etapa03_curvas_ativacoes.png`, `graficos/etapa03_gradiente_por_camada.png`, linhas `e03_*` em `resultados.csv`; escolha: ReLU (`fundamentos/README.md`) | Feito (etapa 03) |
| 3.2 | CNN própria com convolução, pooling, dropout e densa | `cnn_tf.construir_cnn`, `cnn_tf.prever_imagem` | `treino/treinar_cnn.py`, `experimentos/resultados.csv` (`e04_cnn_*`), `modelos_salvos/cnn_tf.keras`; inferência real nas duas fotos de demonstração; testes em `testes/test_cnn.py` | Feito (etapa 04; validação) |
| 3.2 | CNN × MLP achatada; parâmetros, tempo, acurácia | `cnn_tf.construir_mlp_imagens`, `cnn_tf.parametros_por_camada` | `experimentos/etapa04_cnn_mlp.md` (F1 macro 0,8323 × 0,6691), `experimentos/graficos/etapa04_curvas_cnn_mlp.png` | Feito (etapa 04; validação) |
| 3.2 | Recorte, ruído, compressão e mapas/filtros | `cnn_tf.aumentar`, `treinar_cnn.grafico_filtros_e_mapas` | `cnn_com_aumento` × `cnn_sem_aumento`; `experimentos/graficos/etapa04_aumento_exemplos.png`, `etapa04_filtros_conv1.png`, `etapa04_mapas_conv1.png`; F1 macro 0,8321 × 0,8323 | Feito (etapa 04; validação) |
| 3.3 | Limpeza, tokenização, vocabulário e padding | `modelos/pipeline_texto.py` | Testes do pipeline e estatísticas do vocabulário | Planejado |
| 3.3 | LSTM × encoder Transformer; desempenho e tempo | `modelos/lstm_tf.py`, `modelos/finetuning.py` | Tabela LSTM × BERT e discussão de atenção | Planejado |
| 3.4 | Treino do zero × extrator congelado × fine-tuning parcial | `modelos/finetuning.py` | Três execuções, curvas, tempo e parâmetros treináveis | Planejado |
| 3.4 | Embeddings para comentários quase duplicados e projeção 2D | `modelos/embeddings.py` | Busca por cosseno, pares sintéticos e PCA/t-SNE | Planejado |
| 3.4 | Mesma LSTM em TensorFlow e PyTorch, exportada | `modelos/lstm_tf.py`, `modelos/lstm_torch.py` | Métricas, tempo, linhas de código, `.keras` e `.pt` | Planejado |
| 3.5 | Matriz, precisão, recall, F1 macro/por classe, ROC/AUC e limiar | `avaliacao/metricas.py` | Métricas de validação; teste final isolado | Planejado |
| 3.5 | Interpretação de imagem e texto; análise de erros | `avaliacao/interpretacao.py` | Grad-CAM/saliência e atenção/LIME/SHAP | Planejado |
| 3.5 | Viés por subgrupo, LGPD, Model Card e estudo ENADE | `avaliacao/vies.py`, `MODEL_CARD.md` | Auditoria, relatório técnico e estudo de caso | Planejado |
| Tema 5 | Encaminhamento e uma complementar: fila de revisão humana | `dominio/`, `main.py` | Demo com imagem/texto novos e decisão humana registrada | Planejado |
| Transversal | Testes de 4 componentes e reprodução ±1 p.p. | `testes/`, `treino/semente.py` | Relatório de testes e repetição das métricas | Planejado |
| Entregas | Git, testes, relatório de experimentos e PDF técnico de 8–12 páginas | `README.md`, `experimentos/`, relatório final | Checklist de entrega e defesa | Planejado |

## Como atualizar

- Registrar caminho e nome da função **existente** assim que cada módulo for aceito.
- Colocar identificação da execução em `experimentos/resultados.csv`; vincular gráfico/tabela ao resultado, sem inventar valores.
- Informar a partição usada. O teste só pode entrar na avaliação final.
- Se a arquitetura ou o nome de uma função mudar, atualizar esta matriz e o README no mesmo commit.
