# Modelos

## CNN de imagens — `cnn_tf.py` (item 3.2, etapa 04)

```bash
python main.py preparar-dados --conjuntos cifar10   # baixa o CIFAR-10 e grava os índices da validação
python main.py treinar --modelo cnn                 # 3 execuções, gráficos, tabela e modelo salvo
python main.py treinar --modelo cnn --epocas 5      # versão curta para testar a máquina
```

Em CPU, cada época da CNN leva alguns minutos (45 mil imagens). No Colab com GPU, o treino completo leva poucos minutos.

| Função | O que faz |
| --- | --- |
| `construir_cnn()` | conv 32 → pool → conv 64 → pool → conv 128 → pool → dropout → densa 64 → dropout → saída sigmoide |
| `construir_mlp_imagens()` | baseline: pixels achatados (3 072) → densa 128 → dropout → densa 64 → saída |
| `parametros_por_camada()` | tabela de parâmetros por camada |
| `aumentar()` / `criar_dataset()` | recorte com borda espelhada de 4 px, JPEG q 40–90 e ruído σ = 8, **só no treino** |
| `prever_imagem(caminho)` | mesmo pré-processamento do treino (RGB, 32×32, 0..255; a divisão por 255 fica dentro do modelo) → `probabilidade_permitida`, `classe`, `confianca`, `versao_modelo` |
| `treino/treinar_cnn.py` | protocolo, curvas, filtros, mapas, exemplos novos e registro em `resultados.csv` |

### Protocolo (igual para CNN e MLP)

As mesmas divisões (`dados/divisoes`), entrada 32×32, Adam 1e-3, lote 128, até 20 épocas com parada antecipada (`val_loss`, paciência 3, restaura os melhores pesos), pesos de classe calculados no treino (a classe permitida é só 30%) e semente 42. Primeiro treina **sem aumento** (CNN e MLP); depois a CNN **com aumento**. Validação e teste nunca são aumentados. O modelo salvo é a CNN com maior F1 macro na **validação**. O teste fica fechado até a etapa 08.

### Parâmetros (contas para a defesa)

| Camada | Saída | Conta | Parâmetros |
| --- | --- | --- | --- |
| conv1 (3×3, 32 filtros) | 32×32×32 | 3·3·**3**·32 + 32 | **896** |
| conv2 (3×3, 64) | 16×16×64 | 3·3·32·64 + 64 | 18 496 |
| conv3 (3×3, 128) | 8×8×128 | 3·3·64·128 + 128 | 73 856 |
| densa (64) | 64 | 4·4·128·64 + 64 | 131 136 |
| saída | 1 | 64 + 1 | 65 |
| **CNN total** | | | **224 449** |
| MLP: 1ª densa (128) | 128 | **3 072**·128 + 128 | **393 344** |
| **MLP total** | | | **401 665** |

- **Primeira convolução × primeira densa:** a conv1 aprende 32 filtros de 3×3×3 que deslizam pela imagem inteira (compartilhamento de pesos): 896 parâmetros. A primeira densa da MLP liga cada um dos 3 072 pixels a cada neurônio: 393 344 parâmetros, ~439× mais. Além disso, ela perde a noção de vizinhança, porque um pixel deslocado vira outra entrada.
- **Padding:** com `same`, a borda recebe zeros e a conv 3×3 mantém 32×32. Sem padding (`valid`), cada conv tira 2 pixels por dimensão: 32 → 30 → (pool) 15 → 13 → 6 → 4 → 2. A densa ficaria com 2·2·128 = 512 entradas, e a borda da imagem pesaria menos.
- **Pooling:** o max-pool 2×2 guarda o maior valor de cada bloco 2×2 e divide altura e largura por 2 (32 → 16 → 8 → 4). Isso reduz o custo e dá alguma tolerância a pequenos deslocamentos.
- **Onde a rede “respondeu”:** `etapa04_mapas_conv1.png` mostra, para uma imagem permitida e uma fora da política, os mapas da conv1. Regiões claras são onde o filtro reagiu (bordas, contornos, manchas de cor). O Grad-CAM de um acerto e de um erro entra na etapa 08.

### Saídas geradas pelo treino

- `experimentos/etapa04_cnn_mlp.md`: tabela CNN × MLP × CNN com aumento (parâmetros, épocas, tempo, latência, acurácia, precisão, recall, F1 macro, AUC)
- `experimentos/graficos/etapa04_curvas_cnn_mlp.png`: perda e acurácia de treino e validação
- `etapa04_aumento_exemplos.png`, `etapa04_filtros_conv1.png`, `etapa04_mapas_conv1.png`
- `experimentos/etapa04_exemplos_demo.csv`: fotos novas de `dados/amostras/imagens/` e confiança × validação
- `modelos_salvos/cnn_tf.keras` (fora do Git) + `cnn_tf_info.json` (versão, limiar, execução)

> **Situação:** código e testes prontos (`testes/test_cnn.py`). Os números da tabela só existem depois de rodar o treino com o CIFAR-10. Não preencher o relatório antes disso.
