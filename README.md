# Moderação de conteúdo em rede social fictícia

Projeto acadêmico do Tema 5 (AV3). A CLI classifica comentários em português,
classifica imagens segundo a política fictícia de uma rede de fotos de pets e
encaminha casos incertos à revisão humana. Na política de imagens, gato, cão e
ave são permitidos; as demais classes neutras do CIFAR-10 ficam fora do tema.
Isso não as torna ofensivas ou perigosas.

Equipe: Caio Rocha, Guilherme Almeida, Letícia Costa e Larissa Costa.
Repositório coordenado por Caio Rocha. O histórico de commits registra
contribuições dos quatro integrantes.

## Produtos da entrega

- Código e instruções neste repositório, com `requirements.txt`.
- Testes em `testes/`.
- [Relatório de experimentos](relatorios/relatorio_experimentos.pdf), com tabelas e gráficos separados.
- [Relatório técnico](relatorios/relatorio_tecnico.pdf), com 10 páginas.

Os dados reais de texto, o vocabulário derivado deles e os checkpoints grandes
de texto não entram no Git. A CNN selecionada está em
`modelos_salvos/cnn_tf.keras`. Os scripts regeneram a LSTM da demonstração
local e suas configurações. Resultados históricos do BERTimbau estão
documentados, mas seu checkpoint original não foi incluído neste checkout.

## Instalação e primeira execução

Python 3.12. No Windows PowerShell, a partir da raiz do projeto:

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe main.py preparar-dados --conjuntos toldbr
.venv\Scripts\python.exe -m treino.treinar_demo_etapa09
.venv\Scripts\python.exe main.py demonstrar --texto "Hoje gostei da foto" --imagem dados\amostras\imagens\gato_gerado.png
.venv\Scripts\python.exe main.py fila listar
.venv\Scripts\python.exe main.py fila decidir --id ID_EXIBIDO --decisao liberar
```

`preparar-dados` baixa o ToLD-Br na revisão fixada e verifica SHA-256; exige
internet nessa preparação. O treinamento da LSTM gera
`modelos_salvos/lstm_tf.keras`, `pipeline_lstm.json` e limiares da validação.
Depois de preparados os artefatos, a demonstração ocorre localmente, sem API
ou notebook. Para testar apenas a CNN, use `demonstrar --imagem ...`.
O `--modelo auto` seleciona BERT quando o checkpoint original correto está
presente; caso contrário usa a LSTM regenerada. A CLI rejeita pesos cujo SHA-256
não combine com os limiares. `--modelo bert` exige o checkpoint original.

Para uma fila separada durante ensaios, defina `MODERACAO_FILA_DB` para um
caminho SQLite próprio. A fila guarda somente ID sintético, tipo,
probabilidade, motivo, estado e decisão; não guarda texto ou imagem. Use
`fila listar --estado todos` para ver resolvidos. A decisão humana aceita
`liberar` ou `restringir`.

## Reprodução e testes

```powershell
.venv\Scripts\python.exe -m pytest testes -q
.venv\Scripts\python.exe -m avaliacao.calibrar_imagem_etapa09
.venv\Scripts\python.exe main.py --help
```

A calibração da imagem requer o CIFAR-10 local; o script baixa e confere o
pacote oficial quando necessário. Os índices da validação estão versionados.
Para treinar os demais modelos, use `main.py treinar --modelo bots|cnn|lstm-tf|lstm-torch|bert`
e consulte [reprodução das etapas 05–06](docs/reproducao_etapas05_06.md).
Resultados e gráficos estão em `experimentos/`. Use
`python relatorios/gerar_relatorios.py` com ReportLab para reconstruir os PDFs.

## Defesa oral

Após a aprovação interna dos quatro produtos, foram preparados três roteiros
por cor e três versões com embasamento aprofundado em `relatorios/`. Eles não
atribuem cores a integrantes. Amarelo cobre a demonstração de 5 minutos;
laranja e azul dividem os 7 minutos técnicos. As falas têm quatro blocos de
aproximadamente 50 segundos por cor, com pausas operacionais indicadas. Nos
8 minutos finais de arguição, **os quatro integrantes devem estar presentes e
responder ao menos uma pergunta**, conforme o PDF do professor.

O [prompt usado para preparar a defesa](docs/PROMPT_DEFESA_ORAL.md) exige ler
os artefatos finais e proíbe números inventados. O
[guia de arguição individual](docs/GUIA_ARGUICAO_INDIVIDUAL.md) traz as funções
e linhas de código que todos devem saber localizar. Os PDFs podem ser
regenerados com `python relatorios/gerar_defesas.py`.

A LSTM da demonstração tem seed 42, early stopping e limiares escolhidos só na
validação; o teste é usado uma vez para a avaliação final. O BERTimbau da etapa
08 usou outra execução e outro checkpoint. Compare métricas de modelos e
partições correspondentes; as latências de laboratório não são estimativas de
capacidade de produção. Consulte [matriz de requisitos](docs/MATRIZ_REQUISITOS.md)
e [Model Card](MODEL_CARD.md).

## Demonstração e limites

`main.py` apenas orquestra. `dados/` trata proveniência e preparação;
`fundamentos/` contém perceptron e MLP NumPy; `modelos/` contém CNN, LSTMs,
BERTimbau e embeddings; `avaliacao/` calcula métricas e limiares;
`dominio/` aplica a política e mantém a fila. O texto recebe probabilidade
de toxicidade e vai para revisão acima da faixa de liberação. Bloqueio textual
automático está desligado porque a precisão alvo não foi atingida. Uma imagem
com baixa confiança vai à fila; imagem neutra fora do tema pode ser restrita
pela política fictícia.

Exemplos de demonstração são sintéticos e imagens neutras. A aplicação não é
adequada a moderação real sem avaliação, revisão de vieses, controle de acesso,
recursos dos usuários e estudo de escala. O relatório e o Model Card explicam
erros, limitações, licenças, modelos pré-treinados e uso de IA no desenvolvimento.
