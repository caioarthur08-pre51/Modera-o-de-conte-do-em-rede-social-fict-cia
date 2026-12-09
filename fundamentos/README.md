# Fundamentos (item 3.1) — etapa 03

Perceptron e MLP feitos **só com NumPy**: sem TensorFlow, PyTorch ou scikit-learn. O teste `test_fundamentos_nao_usam_frameworks` confere os imports. Para reproduzir:

```bash
python main.py treinar --modelo bots     # XOR, gradiente numérico, ativações, gradiente por camada
python -m pytest testes/test_fundamentos.py
```

| Arquivo | Conteúdo |
| --- | --- |
| `ativacoes.py` | sigmoide, tanh, ReLU, Leaky ReLU e derivadas (recebem a pré-ativação `z`) |
| `perceptron_numpy.py` | `Perceptron`: `forward`, `prever`, `perda` (entropia cruzada), `gradientes`, `passo`, `treinar` |
| `mlp_numpy.py` | `MLP`: `forward` (com cache), `backward`, `passo`, `treinar` (minilotes) |
| `gradiente_numerico.py` | diferenças finitas centrais e erro relativo (tolerância `1e-6`) |
| `../treino/experimento_fundamentos.py` | os quatro experimentos, gráficos e registro no `resultados.csv` |

## Derivação da retropropagação (MLP d-h-1)

Forward: `Z1 = X·W1 + b1`, `A1 = g(Z1)`, `Z2 = A1·W2 + b2`, `P = σ(Z2)`, `L = -média[y·log P + (1-y)·log(1-P)]`.

1. **Saída.** Com sigmoide e entropia cruzada, `dL/dZ2 = (P - Y)/n`. A derivada da sigmoide se cancela com a do log, então o erro da saída é só “previsto menos real”.
2. **Pesos da saída.** `Z2` depende de `W2` multiplicado por `A1`, logo `dL/dW2 = A1ᵀ·dZ2` e `dL/db2 = Σ dZ2`.
3. **Volta para a camada oculta.** `dL/dA1 = dZ2·W2ᵀ`: cada neurônio oculto recebe o erro proporcional ao peso que o liga à saída.
4. **Passa pela ativação.** `dL/dZ1 = dL/dA1 ⊙ g'(Z1)`. **Este é o gradiente da camada oculta**: linha `dZ = dA * self.dg(Z[k - 1])` em `MLP.backward`.
5. **Pesos da entrada.** `dL/dW1 = Xᵀ·dZ1` e `dL/db1 = Σ dZ1`.
6. **Atualização.** `W ← W - η·dL/dW` (`MLP.passo`).

Em palavras: `dL/dW` = (entrada que chegou à camada)ᵀ × (erro que voltou até ela). As dimensões estão anotadas no topo de `mlp_numpy.py`.

**Se trocar sigmoide por ReLU:** só muda `g'(Z1)` no passo 4. Com sigmoide, `g' ≤ 0,25`, então o erro sempre encolhe ao voltar. Com ReLU, `g' = 1` onde o neurônio está ativo (o erro passa inteiro) e `0` onde está inativo.

## Resultados (semente 42, partição de validação)

**XOR** (`etapa03_xor_fronteiras.png`): o perceptron fica em **50%** e a MLP 2-4-1 (tanh) chega a **100%**. Nenhuma reta separa `{(0,1),(1,0)}` de `{(0,0),(1,1)}`. Para a entropia cruzada, o melhor ponto do perceptron é `w ≈ 0` (todas as probabilidades em 0,5), e a perda trava em `ln 2 ≈ 0,693`. A camada oculta cria duas fronteiras e as combina.

**Gradiente analítico × numérico** (`experimentos/etapa03_gradiente_numerico.csv`): o pior erro relativo é **1,3·10⁻⁹**, contra a tolerância documentada de 10⁻⁶. A medida usa a norma de cada tensor; a justificativa está em `gradiente_numerico.py`.

**Bots — mesmo protocolo** (4-16-1, 150 épocas, taxa 0,1, lote 64, mesma divisão e semente; `etapa03_curvas_ativacoes.png`):

| Modelo | Acurácia | Precisão (bot) | Recall (bot) | F1 macro | AUC | Perda val. final | Tempo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Perceptron | 0,9233 | 0,9028 | 0,8834 | 0,9166 | 0,9650 | — | 0,05 s |
| MLP sigmoide | 0,9289 | 0,9146 | 0,8865 | 0,9225 | 0,9674 | 0,1959 | 1,5 s |
| MLP tanh | 0,9356 | 0,9295 | 0,8896 | 0,9296 | 0,9730 | 0,1774 | 0,6 s |
| **MLP ReLU** | **0,9356** | **0,9295** | **0,8896** | **0,9296** | **0,9742** | **0,1761** | 0,5 s |

**Desaparecimento do gradiente** (`etapa03_gradiente_por_camada.png`, MLP com 6 camadas ocultas de 16, na inicialização). Com sigmoide, a norma do gradiente cai de 0,42 na última camada para **0,00008 na primeira (≈5 000× menor)**. Com tanh e ReLU ela fica entre 0,2 e 1,2 em todas as camadas. O painel da direita das curvas mostra o mesmo efeito na rede rasa: o gradiente de `W1` com sigmoide é cerca de 2× menor desde o início, e por isso ela aprende mais devagar e para numa perda maior.

## Escolha da ativação: ReLU

- Nas curvas reais, a ReLU teve a **menor perda de validação (0,1761)**, a **maior AUC (0,9742)** e o menor tempo. Empatou com a tanh em acurácia e F1.
- A sigmoide ficou atrás em tudo. Ela aprende mais devagar porque `g' ≤ 0,25` e tem o menor gradiente de `W1`.
- Numa rede rasa a diferença é pequena (cerca de 0,7 ponto entre sigmoide e ReLU). O argumento decisivo vem da rede profunda: a ReLU mantém o gradiente nas camadas iniciais, e a sigmoide o perde. Por isso a ReLU é a escolha padrão para as camadas ocultas dos modelos seguintes (CNN, MLP de imagens).
- A MLP supera o perceptron (+1,2 ponto de acurácia, +0,9 ponto de AUC). O ganho é modesto porque os bots sintéticos são quase separáveis por uma reta depois do `log`. O limite vem da sobreposição proposital do gerador (`dados/bots_sinteticos.py`), não do modelo.
- Não há overfitting: as curvas de treino e validação ficam coladas (diferença < 1 ponto).

O teste dos bots continua fechado até a avaliação final.
