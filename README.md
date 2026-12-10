# Moderação de conteúdo em rede social fictícia

Projeto acadêmico do Tema 5 de Deep Learning e Machine Learning. A aplicação final deverá classificar comentários em português, identificar imagens fora da política de uma plataforma fictícia e encaminhar casos incertos à revisão humana. As etapas 01–03 já estabeleceram o contrato, prepararam os dados e executaram os fundamentos em NumPy. A etapa 04 implementa a classificação de imagens; texto, fluxo de moderação e avaliação final pertencem às etapas seguintes.

## Escopo fixado

- **Texto:** classificação binária de toxicidade. A etapa 02 documenta a fonte ToLD-Br, a conversão dos rótulos, a substituição de identificadores e as divisões em `dados/README.md`.
- **Imagem:** a plataforma fictícia aceita fotos de gatos, cães e aves. As outras classes do CIFAR-10 são `fora_da_politica`, o que não significa conteúdo perigoso ou ofensivo.
- **Contas:** atributos e rótulos de bots serão sintéticos.
- **Complementar:** fila persistente de revisão humana para casos de baixa confiança. O fluxo simples de encaminhamento faz parte do tema; a fila com decisão registrada é a funcionalidade complementar.
- **Interface:** linha de comando em Python. `main.py` apenas orquestra módulos; não há requisito de site ou API.

Os cinco itens obrigatórios da ementa, testes, relatórios e defesa estão mapeados em [docs/MATRIZ_REQUISITOS.md](docs/MATRIZ_REQUISITOS.md). As instruções de cada etapa estão no [plano do Notion](https://app.notion.com/p/41ce84185835809ba897f8be30b046cf).

## Ambiente

Use Python 3.12. No Windows:

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe main.py --help
```

Em Colab, use uma sessão com Python 3.12 (versão de ambiente 2026.01), instale as versões de `requirements.txt` e registre a GPU e as versões realmente usadas no experimento. A etapa 04 usa GPU T4 para o treino do CIFAR-10.

O módulo `treino/semente.py` fixa a semente padrão `42` para `random`, NumPy e, quando instalados, TensorFlow e PyTorch. Toda execução experimental deverá registrar semente, versões, dispositivo, partição e tempo em `experimentos/resultados.csv`.

## Contrato da linha de comando

`python main.py --help` apresenta os comandos. Preparação de dados e treinos de bots e imagens já estão conectados; os demais comandos permanecem como contrato para as etapas seguintes:

| Comando | Finalidade | Etapa de implementação |
| --- | --- | --- |
| `python main.py preparar-dados` | Obter, documentar e dividir dados | 02 |
| `python main.py treinar --modelo bots` | Treinar perceptron/MLP de bots | 03 |
| `python main.py treinar --modelo cnn` | Treinar CNN e baseline de imagem | 04 |
| `python main.py treinar --modelo lstm-tf` | Treinar LSTM em TensorFlow | 05 |
| `python main.py treinar --modelo lstm-torch` | Treinar LSTM em PyTorch | 05 |
| `python main.py treinar --modelo bert` | Comparar as três estratégias de transferência | 06 |
| `python main.py avaliar --modelo NOME` | Calcular métricas e gerar evidências | 08 |
| `python main.py demonstrar --texto "..." --imagem CAMINHO` | Inferência ao vivo e encaminhamento | 09 |
| `python main.py fila listar` | Ver casos pendentes | 09 |

O contrato pode receber parâmetros adicionais quando os módulos forem implementados. Os nomes acima devem permanecer estáveis para a demonstração e o README final.

## Estrutura

- `dados/`: proveniência, licença/termos, rótulos e divisões. Dados brutos não são versionados.
- `dominio/`: política fictícia e, depois, decisões de moderação.
- `fundamentos/`: perceptron e MLP feitos somente com NumPy.
- `modelos/`: CNN, LSTM, Transformer/fine-tuning e embeddings.
- `treino/`: semente e laços de treino.
- `avaliacao/`: métricas, interpretação e análise de viés.
- `experimentos/`: resultados e gráficos reproduzíveis.
- `modelos_salvos/`: pesos finais ou instruções e script para regenerá-los.
- `notebooks/`: somente exploração e visualização.
- `testes/`: testes automatizados dos componentes exigidos.

## Regras de trabalho

Dividir treino, validação e teste **antes** de pré-processar; ajustar vocabulário, escala, aumento de dados e limiares sem usar o teste. O teste só entra na avaliação final. Não versionar dados pessoais, comentários ofensivos reais ou cópias brutas dos conjuntos. Os experimentos precisam ser reproduzíveis com tolerância de ±1 ponto percentual. Todos os integrantes devem contribuir em commits e ser capazes de explicar qualquer módulo.

O relatório final declarará o apoio de IA usado no projeto. Até a etapa 04, Codex auxiliou na organização do escopo, na revisão dos dados e do código, na correção do aumento de imagens, na produção de duas imagens neutras de demonstração e na execução do treino de imagem. Os dados de treino e validação são do CIFAR-10; as imagens geradas são somente exemplos externos para a demonstração.
