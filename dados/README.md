# Dados e proveniência (etapa 02)

Todos os conjuntos são obtidos e divididos por script, com semente fixa `42`. **Dados brutos e textos não entram no Git** (`dados/brutos/` e `dados/processados/` estão no `.gitignore`). O repositório guarda só scripts, arquivos de IDs das divisões, contagens e amostras **sintéticas** de demonstração.

```bash
python main.py preparar-dados                      # os três conjuntos
python main.py preparar-dados --conjuntos toldbr bots
```

## 1. Fontes

| Conjunto | URL oficial | Autoria | Licença / termos | Obtenção | Colunas / classes | Tamanho | Finalidade |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ToLD-Br | [github.com/joaoaleite/ToLD-Br](https://github.com/joaoaleite/ToLD-Br), arquivo `ToLD-BR.csv`, commit `6b325d2` (22/02/2025) | Leite, Silva, Bontcheva e Scarton (AACL-IJCNLP 2020) | CC BY-SA 4.0 (arquivo `LICENSE_ToLD-Br.txt` dos autores). Exige atribuição; obras derivadas na mesma licença | 09/12/2026, via script; SHA-256 `a905b90d…8203c90` conferido | `text` + 6 categorias (`homophobia`, `obscene`, `insult`, `racism`, `misogyny`, `xenophobia`), cada uma com 0 a 3 votos de anotadores | 21 000 tweets, 2,4 MB | Toxicidade binária (LSTM, Transformer, BERT) |
| CIFAR-10 | [cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html), pacote `cifar-10-python.tar.gz` | Krizhevsky, Nair e Hinton (relatório técnico de 2009) | A página não traz licença formal; o único termo publicado é citar o relatório técnico *Learning Multiple Layers of Features from Tiny Images* (2009). Ver seção 5 | 10/12/2026; [espelho Zenodo](https://zenodo.org/records/10089977) do pacote oficial, MD5 completo `c58f30108f718f92721af3b95e74349a` conferido antes da extração pelo script | 10 classes, imagens RGB 32×32 | 50 000 treino + 10 000 teste oficial, 163 MB | Imagem permitida × fora da política (CNN) |
| Bots fictícios | Gerado pelo grupo (`dados/bots_sinteticos.py`, versão `bots-v1`) | Grupo 5 | Autoria própria | Regenerado pelo script | `posts_por_hora`, `idade_conta_dias`, `seguidores`, `proporcao_links`; rótulo `bot` | 6 000 contas | Perceptron e MLP em NumPy (item 3.1) |

Citação do ToLD-Br: Leite, J. A.; Silva, D.; Bontcheva, K.; Scarton, C. *Toxic Language Detection in Social Media for Brazilian Portuguese: New Dataset and Multilingual Analysis*. AACL-IJCNLP 2020, p. 914–924.

No Colab da etapa 04, o mesmo pacote CIFAR-10 foi obtido pelo [espelho acadêmico MIT Open Learning](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python), mais rápido naquela sessão. O MD5 `c58f30108f718f92721af3b95e74349a` confirmou que o conteúdo é idêntico ao pacote oficial antes do treino.

## 2. Regra de rótulo do ToLD-Br

**Versão `v1-maioria-2de3-em-qualquer-categoria`** (`dados/texto_toldbr.py`, `rotulo_toxico`):

> Um comentário é **tóxico (1)** se **pelo menos 2 dos 3 anotadores** marcaram **a mesma categoria** (qualquer uma das seis). Caso contrário, é **não tóxico (0)**.

Motivo: um único voto é frágil (concordância baixa entre anotadores), e exigir 3 votos deixaria só 5,6% de positivos. A maioria simples por categoria é a regra mais fácil de defender. Distribuição obtida: **4 061 tóxicos (19,3%)** e **16 936 não tóxicos** após as exclusões. Como a classe tóxica é minoritária, acurácia sozinha engana: usaremos precisão, recall e F1 da classe tóxica.

Se a regra mudar, criar `v2` em `texto_toldbr.py`, registrar aqui **antes** de treinar e refazer a divisão.

## 3. Privacidade e o conflito com a regra de textos sintéticos

O PDF sugere o ToLD-Br, mas também diz que nenhum dado pessoal real pode ser usado e que textos de pessoas devem ser sintéticos. São tweets reais. Tratamos assim:

1. **Substituição de identificadores** (`anonimizar`): perfis `@...` → `<usuario>`, URLs → `<url>`, e-mails → `<email>`, telefones → `<telefone>`. O próprio conjunto já troca a maioria das menções por `@user`.
2. **Exclusão** (`tem_documento`): textos com padrão de CPF/CNPJ ou sequências de 11+ dígitos são removidos, porque não dá para tratar com segurança. Foram **3 exclusões**; nenhum texto ficou vazio.
3. **Limitação**: nomes próprios dentro do texto (ex.: “a fulana me mandou…”) não são detectáveis com segurança por regra. Por isso os textos tratados ficam **só na máquina local** e nunca no Git, na demonstração ou no relatório.
4. **Demonstração e relatório usam só exemplos sintéticos** escritos pelo grupo: `dados/amostras/comentarios_sinteticos.csv`. Nenhum comentário ofensivo real é reproduzido.

O relatório técnico deve registrar essa tensão: usamos o conjunto público para treinar porque o próprio enunciado o sugere e porque gerar 20 mil comentários sintéticos realistas não seria viável. Mas tratamos os dados como pessoais (LGPD: minimização e finalidade) e não os publicamos.

## 4. Divisão do ToLD-Br

1. Agrupamento de duplicatas (`agrupar_duplicatas`): textos com a mesma forma normalizada (sem acento, sem `rt`, sem marcadores, letras repetidas reduzidas) ficam no mesmo grupo. Quase idênticos são achados por MinHash e confirmados pelo **Jaccard ≥ 0,8** dos 4-gramas de caracteres.
2. Divisão **por grupo**, estratificada pelo rótulo, 70/15/15 (`dividir_por_grupo`). Assim um retweet não cai no treino enquanto o original fica no teste.

Resultado (`dados/divisoes/toldbr_resumo.csv`): 20 997 linhas em 20 412 grupos. 445 grupos têm mais de um texto (1 030 linhas), e 101 deles têm rótulos diferentes entre os membros (ruído de anotação). Todos os membros de um grupo estão na mesma partição.

| partição | não tóxico | tóxico | total |
|---|---|---|---|
| treino | 11 840 | 2 842 | 14 682 |
| validação | 2 550 | 608 | 3 158 |
| teste | 2 546 | 611 | 3 157 |
| **total** | **16 936** | **4 061** | **20 997** |

Arquivo versionado: `dados/divisoes/toldbr_divisao.csv` (`id` = linha na versão fixada, `grupo`, `rotulo`, `particao`). Sem texto.

## 5. CIFAR-10 e a política fictícia

- Mapeamento (`dominio/politica.py`): **gato, cão e ave → `permitida`**; avião, automóvel, cervo, sapo, cavalo, navio e caminhão → `fora_da_politica`. É uma regra **inventada** para simular uma plataforma de fotos de pets. Nenhuma classe representa conteúdo perigoso, explícito ou violento, e a CNN não aprende a detectar dano real.
- **Teste oficial preservado** (10 000). Validação = 5 000 imagens tiradas **só do treino original**, estratificadas pelas 10 classes (500 por classe). Índices em `dados/divisoes/cifar10_validacao_indices.csv`.
- Contagens confirmadas pela execução em `dados/divisoes/cifar10_contagens.md`:

| partição | fora da política | permitida | total |
|---|---|---|---|
| treino | 31 500 | 13 500 | 45 000 |
| validação | 3 500 | 1 500 | 5 000 |
| teste | 7 000 | 3 000 | 10 000 |

- **Termos:** a página oficial não publica licença formal, só o pedido de citação do relatório técnico. As imagens foram coletadas da web para o projeto *80 Million Tiny Images*, então os direitos de cada imagem não estão documentados. Para um trabalho acadêmico sem fins comerciais, citamos o relatório e **não redistribuímos imagens** no repositório. Se o professor exigir licença explícita, a proposta é trocar por um conjunto de animais × objetos com licença clara (a escolher e aprovar com o professor) **antes** de mudar a fonte. O código de divisão e a política continuam iguais.

## 6. Bots sintéticos

`dados/bots_sinteticos.py` documenta o gerador. O rótulo é sorteado primeiro (35% bots), e os atributos vêm da distribuição da classe. Não há regra “posts > X ⇒ bot”. A sobreposição é proposital: 15% de humanos muito ativos e 15% de bots disfarçados. Uma regressão logística acerta ≈92% na validação, então o problema não é trivial. A divisão (70/15/15 estratificada) é feita **antes** da padronização; `ajustar_escala` usa só o treino.

| partição | humano | bot | total |
|---|---|---|---|
| treino | 2 680 | 1 520 | 4 200 |
| validação | 574 | 326 | 900 |
| teste | 575 | 325 | 900 |

## 7. Arquivos

| Caminho | Versionado? | Conteúdo |
| --- | --- | --- |
| `dados/texto_toldbr.py`, `imagens_cifar10.py`, `bots_sinteticos.py`, `preparar.py` | sim | obtenção e preparo |
| `dados/divisoes/*_divisao.csv`, `cifar10_validacao_indices.csv` | sim | IDs e partição, sem texto ou imagem |
| `dados/divisoes/*_contagens.md`, `toldbr_resumo.csv` | sim | quantidade por classe |
| `dados/amostras/` | sim | exemplos **sintéticos** para a demonstração |
| `dados/brutos/`, `dados/processados/` | **não** | downloads e textos tratados |

## 8. Regras para as próximas etapas

- Vocabulário, normalização, augmentation, escala e limiares são ajustados **só no treino**, com escolhas feitas na validação.
- **O teste fica fechado** até a avaliação final (etapa 08).
- Qualquer mudança de regra ou de divisão gera nova versão registrada aqui antes do treino.
