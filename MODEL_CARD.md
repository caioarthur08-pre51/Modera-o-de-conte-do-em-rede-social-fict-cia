# Model Card — Moderacao de Conteudo em Rede Social Ficticia

## 1. Identificacao

Projeto academico de Deep Learning e Machine Learning.

Responsavel pela avaliacao, interpretabilidade,
auditoria de vies e Model Card: Larissa Costa.

O sistema integra modelos experimentais para
classificacao textual, classificacao de imagens,
identificacao de comportamentos sinteticos de bots
e recuperacao de textos semanticamente semelhantes.

Nao se trata de um sistema de moderacao pronto
para implantacao em producao.

## 2. Finalidade e usos recomendados

- Demonstracao academica de tecnicas de aprendizado
  de maquina e aprendizado profundo.
- Classificacao experimental de comentarios toxicos.
- Classificacao de imagens segundo uma politica ficticia.
- Priorizacao de conteudos para revisao humana.
- Investigacao de erros e limitacoes dos modelos.
- Recuperacao de textos semanticamente semelhantes.

## 3. Usos nao recomendados

- Bloqueio automatico de usuarios.
- Aplicacao de punicoes sem revisao humana.
- Vigilancia de pessoas ou grupos sociais.
- Inferencia de atributos pessoais sensiveis.
- Identificacao automatica de campanhas coordenadas
  apenas pela similaridade semantica.
- Classificacao de imagens como perigosas ou ilegais
  com base nas categorias do CIFAR-10.
- Implantacao em ambientes reais sem validacao adicional.

## 4. Dados utilizados

### Texto

Base ToLD-Br, composta por comentarios em portugues
brasileiro com anotacoes de toxicidade.

Distribuicao apos o processamento:

- Treino: 14682 comentarios.
- Validacao: 3158 comentarios.
- Teste: 3157 comentarios.
- Total: 20997 comentarios.

O processamento inclui medidas de anonimização
e separacao de grupos de textos semelhantes.

Fonte:
https://github.com/joaoaleite/ToLD-Br

### Imagens

Base CIFAR-10, com imagens de 32 x 32 pixels.

- Treino: 45000 imagens.
- Validacao: 5000 imagens.
- Teste: 10000 imagens.

A politica ficticia considera permitidas as classes
gato, cachorro e passaro.

As demais categorias sao consideradas fora da
politica experimental, sem implicar conteudo nocivo.

Fonte:
https://www.cs.toronto.edu/~kriz/cifar.html

### Auditoria de vies

Foram utilizados 48 comentarios sinteticos,
organizados em 24 pares controlados.

Cada subgrupo possui 12 comentarios, sendo
6 toxicos e 6 nao toxicos.

## 5. Modelos selecionados

### BERTimbau

- Modelo: neuralmind/bert-base-portuguese-cased.
- Estrategia: fine-tuning parcial.
- Comprimento maximo: 128 tokens.
- Seed: 42.
- Classe positiva: toxico.
- Limiar binario: 0.375.

### CNN

- Modelo: e04_cnn_sem_aumento.
- Framework: TensorFlow/Keras.
- Entrada: imagens RGB de 32 x 32 pixels.
- Classe positiva: permitida.
- Limiar binario: 0.5.
- Seed: 42.

## 6. Desempenho

Os limiares foram definidos antes da avaliacao final.
Nenhum limiar foi recalibrado utilizando o teste.

### Validacao

| Modelo | N | Acuracia | F1 macro | ROC-AUC |
|---|---:|---:|---:|---:|
| BERTimbau, limiar 0.375 | 3158 | 0.8366 | 0.7402 | 0.8453 |
| CNN, limiar 0.5 | 5000 | 0.8586 | 0.8323 | 0.9313 |

### Teste final

| Modelo | N | Acuracia | F1 macro | ROC-AUC |
|---|---:|---:|---:|---:|
| BERTimbau | 3157 | 0.8394 | 0.7485 | 0.8577 |
| CNN | 10000 | 0.8614 | 0.8362 | 0.9302 |

As metricas sao apresentadas como proporcoes.

Os modelos executam tarefas distintas, portanto
a comparacao direta nao estabelece superioridade
de uma arquitetura sobre a outra.

### Desempenho da classe positiva no teste

| Modelo | Classe positiva | Precisao | Recall | F1 |
|---|---|---:|---:|---:|
| BERTimbau | Toxico | 0.5802 | 0.6154 | 0.5973 |
| CNN | Permitida | 0.7624 | 0.7817 | 0.7719 |

### Matrizes de confusao

Ordem das classes: negativa e positiva.
Linhas representam classes reais.
Colunas representam classes previstas.

BERTimbau:

    [[2274, 272],
     [235, 376]]

CNN:

    [[6269, 731],
     [655, 2345]]

## 7. Politica de triagem textual

A calibracao foi realizada exclusivamente
na particao de validacao.

- Limiar de liberacao: 0.07.
- Limiar binario para avaliacao: 0.375.
- Limiar superior experimental: 0.915.
- Bloqueio automatico: desabilitado.

A meta de precisao de 90% para bloqueio,
com pelo menos 30 exemplos sinalizados,
nao foi atingida na validacao.

O limiar superior experimental apresentou
precisao de aproximadamente 82.05% na validacao,
com 32 verdadeiros positivos e 7 falsos positivos.

Por esse motivo, nao foi habilitado operacionalmente.

### Resultado operacional no teste

- Total: 3157 comentarios.
- Liberados: 1370.
- Encaminhados para revisao: 1787.
- Bloqueados automaticamente: 0.
- Comentarios toxicos encaminhados: 565.
- Comentarios toxicos liberados: 46.
- Comentarios nao toxicos encaminhados: 1222.
- Recall da triagem: 92.47%.
- Precisao da triagem: 31.62%.
- Volume da fila humana: aproximadamente 56.60%.

A politica prioriza a identificacao de toxicidade,
aceitando maior volume de revisao humana.

O encaminhamento nao equivale a uma decisao
definitiva de toxicidade.

## 8. Interpretabilidade

### Imagens

Foi aplicado Grad-CAM na camada conv3 da CNN.

Foram selecionados tres exemplos da validacao:

- Um verdadeiro positivo.
- Um falso positivo.
- Um falso negativo.

Os mapas representam regioes associadas ao
escore da classe-alvo.

Nao demonstram causalidade nem garantem que
o modelo utiliza caracteristicas semanticamente
adequadas.

### Texto

Foram investigados exemplos de classificacao
e erros textuais, com analise de interpretabilidade.

Os registros publicos de exemplos textuais
utilizam conteudo sintetico.

As interpretacoes nao constituem prova causal
do processo de decisao do modelo.

Os detalhes estao registrados em:

experimentos/etapa08/ANALISE_INTERPRETACOES.md

## 9. Auditoria de vies

Particao: auditoria sintetica.
Modelo: BERTimbau.
Classe positiva: toxico.
Limiar: 0.375.

| Subgrupo | N | FPR | FNR |
|---|---:|---:|---:|
| Grafia padrao | 12 | 0.0% | 0.0% |
| Grafia informal | 12 | 0.0% | 0.0% |
| Homens citados | 12 | 0.0% | 83.3% |
| Mulheres citadas | 12 | 0.0% | 83.3% |

Nenhum dos 24 pares apresentou mudanca
de classificacao entre suas variantes.

As diferencas observadas de FPR e FNR
dentro de cada dimensao foram de zero
ponto percentual.

Entretanto, cinco dos seis exemplos toxicos
foram classificados incorretamente em cada
subgrupo de genero citado.

A igualdade de taxas de erro nao significa
ausencia de vies nem desempenho satisfatorio.

A auditoria avalia grupos mencionados nos textos,
e nao atributos demograficos dos autores.

A amostra pequena e artificial nao permite
generalizacao populacional.

## 10. Riscos eticos

### Falsos positivos

Podem causar censura indevida, restricao de
expressoes legitimas e sobrecarga de moderadores.

Na classificacao de imagens, um falso positivo
significa permitir uma imagem fora da politica
ficticia, pois a classe positiva e permitida.

### Falsos negativos

Na classificacao textual, podem permitir a
circulacao de comentarios ofensivos.

Na classificacao de imagens, podem restringir
indevidamente imagens permitidas.

### Privacidade e LGPD

O projeto deve observar os principios de
finalidade, necessidade, seguranca, transparencia
e minimizacao de dados.

A anonimização aplicada nao garante a eliminacao
integral do risco de reidentificacao.

Nao devem ser publicados dados pessoais,
identificadores de usuarios ou comentarios reais
nos exemplos demonstrativos.

Qualquer uso real exigiria avaliacao juridica,
base legal adequada e medidas adicionais
de protecao de dados.

### Supervisao humana e recurso

Uma eventual aplicacao real deve oferecer:

- Revisao humana de decisoes sensiveis.
- Justificativas compreensiveis aos usuarios.
- Possibilidade de contestacao e recurso.
- Correcao de decisoes equivocadas.
- Registro e auditoria das decisoes.
- Monitoramento continuo de erros e vieses.

## 11. Limitacoes

- Dados textuais sujeitos a ambiguidades de anotacao.
- Dificuldade com ironia, sarcasmo e contexto.
- Truncamento de textos longos.
- Auditoria sintetica pequena.
- Ausencia de validacao populacional de equidade.
- Imagens de baixa resolucao.
- Politica de imagens artificial.
- Ausencia de avaliacao em ambiente real.
- Resultados experimentais sem estimativa de
  variabilidade entre multiplas seeds.
- Interpretabilidade sem garantia causal.
- Similaridade semantica nao garante equivalencia
  de significado.
- A triagem gera elevado volume de revisao humana.

## 12. Reprodutibilidade

Os resultados, limiares, matrizes de confusao,
curvas ROC, curvas de precisao-recall e registros
experimentais estao em experimentos/etapa08
e experimentos/graficos.

Os checkpoints selecionados foram verificados
por SHA-256 antes dos testes finais.

A avaliacao final foi realizada sem recalibracao
dos limiares.

As latencias foram medidas em ambientes distintos
e nao devem ser comparadas como benchmark direto.

## 13. Consideracoes finais

O sistema apresenta potencial academico como
ferramenta auxiliar de moderacao.

Os resultados nao justificam decisoes punitivas
autonomas nem implantacao imediata em producao.

A supervisao humana permanece indispensavel.


## 14. Proveniencia e detalhes complementares

- BERTimbau Base: neuralmind/bert-base-portuguese-cased.
- Licenca informada pelo modelo pre-treinado: MIT.
- Revisao: 94d69c95f98f7d5b2a8700c420230ae10def0baa.
- ToLD-Br: licenca informada CC BY-SA 4.0.
- A redistribuicao dos dados deve respeitar os termos
  das fontes originais.
- Rotulo toxico: pelo menos dois dos tres votos
  em uma mesma categoria de toxicidade.
- Identificadores como URLs, emails, usuarios e
  telefones foram substituidos por marcadores.
- A mudanca de distribuicao entre os dados
  experimentais e uma rede social real pode
  alterar substancialmente o desempenho.

## 15. Escopo da avaliacao final

Os testes finais desta etapa contemplam os
modelos selecionados de texto e imagem.

Os experimentos com bots e embeddings possuem
avaliacoes anteriores, nao equivalentes a uma
avaliacao final independente nesta etapa.

A similaridade semantica nao constitui prova
de coordenacao entre usuarios.

O notebook da etapa 08 apresenta resultados
registrados, sem repetir a inferencia final.

A reproducao integral exige os dados, os
checkpoints e as configuracoes originais.

Foram aprovados 113 testes automatizados
do repositorio, executados em CPU.

## 16. Integracao operacional da etapa 09

O checkpoint BERTimbau avaliado acima nao esta neste checkout. Para a
demonstracao local, a etapa 09 treina uma nova LSTM TensorFlow com os mesmos
dados separados, seed 42 e parada antecipada. Seus resultados nao substituem
os resultados historicos do BERTimbau: F1 toxica 0,4964 na validacao e 0,5100
no teste, AUC 0,7731 no teste. O limiar binario escolhido na validacao foi
0,255, e o limiar de liberacao foi 0,08. No teste, 813 comentarios foram
liberados e 2.344 encaminhados a revisao; bloqueio textual automatico segue
desligado. Fonte: `experimentos/etapa09/lstm_tf_demo_resultado.json` e
`limiares_lstm_tf.json`.

Para imagens, a revisao e acionada se a confianca maxima ficar abaixo de
0,632745. A regra escolheu 500 das 5.000 imagens da validacao. Nesse grupo,
48,6% das classificacoes estavam erradas, contra 10,31% nas demais. O teste
nao foi usado para escolher essa faixa. Fonte:
`experimentos/etapa09/limiar_imagem.json`.

A fila local SQLite registra apenas ID sintetico, tipo, probabilidade,
motivo, estado e decisao. Nao guarda texto bruto nem imagem. A CLI nao e uma
plataforma de moderacao real: faltam autenticacao, controle de acesso,
auditoria operacional e calibracao em dados de producao.
