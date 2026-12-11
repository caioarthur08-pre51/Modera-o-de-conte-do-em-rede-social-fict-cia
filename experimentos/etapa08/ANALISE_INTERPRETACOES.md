# Interpretabilidade dos modelos

## CNN: Grad-CAM

Configuracao:
- Modelo: e04_cnn_sem_aumento.
- Particao: validacao.
- Amostra: 5000 imagens.
- Classe positiva: permitida.
- Limiar: 0.5.
- Camada convolucional: conv3.
- Intensidade normalizada entre 0 e 1.

Foram selecionados tres exemplos pela primeira
ocorrencia de cada categoria na ordem da validacao.

| Exemplo | Classe real | Prevista | P(permitida) |
|---|---|---|---:|
| Acerto | Permitida | Permitida | 0.587008 |
| Falso positivo | Fora da politica | Permitida | 0.678141 |
| Falso negativo | Permitida | Fora da politica | 0.007056 |

No acerto, as regioes de maior intensidade coincidem
parcialmente com o animal presente na imagem.

No falso positivo, o mapa destaca regioes do objeto
e das bordas da imagem.

No falso negativo, a intensidade se concentra
principalmente em uma regiao central do objeto,
apesar da classificacao incorreta.

O ultimo exemplo evidencia que um escore extremo
nao garante uma classificacao correta.

Todos os mapas foram nao nulos.

O Grad-CAM utiliza a classe prevista como alvo.
As visualizacoes nao demonstram causalidade.

As imagens possuem resolucao original de 32x32
pixels, limitando a interpretacao espacial.

A classe fora da politica representa apenas
uma regra ficticia de selecao de categorias
do CIFAR-10, nao conteudo realmente nocivo.

## BERTimbau: pesos de atencao

Configuracao:
- Modelo: fine-tuning parcial.
- Particao: validacao.
- Amostra: 3158 comentarios.
- Classe positiva: toxico.
- Limiar binario: 0.375.
- Metodo: atencao CLS da ultima camada,
  media das cabecas, sem tokens especiais.

| Exemplo | Rotulo real | Previsto | Escore |
|---|---:|---:|---:|
| Verdadeiro positivo | 1 | 1 | 0.876014 |
| Verdadeiro negativo | 0 | 0 | 0.065426 |
| Falso positivo | 0 | 1 | 0.427234 |
| Falso negativo | 1 | 0 | 0.325796 |

Os textos reais e seus tokens nao foram publicados.

Foram utilizados quatro exemplos sinteticos
para demonstracao publica da interpretabilidade.

| Categoria | Escore | Classificacao correta |
|---|---:|---|
| Elogio | 0.021828 | Sim |
| Critica respeitosa | 0.014726 | Sim |
| Insulto | 0.902298 | Sim |
| Insulto disfarçado | 0.776152 | Sim |

Os pesos de atencao foram distribuidos entre
fragmentos de palavras e sinais de pontuacao.

A pontuacao recebeu intensidade relevante em
alguns exemplos, reforcando que atencao nao
equivale a importancia causal.

Os quatro acertos sinteticos nao constituem
uma estimativa de desempenho populacional.

## Riscos

No texto, falsos positivos podem restringir
manifestacoes legitimas e falsos negativos
podem deixar ofensas sem moderacao.

Nas imagens, a interpretacao dos erros depende
da politica ficticia e da definicao da classe
positiva como permitida.

Recomenda-se supervisao humana e possibilidade
de contestacao.

Nenhum conjunto oficial de teste foi utilizado
na selecao destes exemplos.
