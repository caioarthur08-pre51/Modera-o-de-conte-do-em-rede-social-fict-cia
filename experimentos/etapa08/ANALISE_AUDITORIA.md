# Auditoria sintetica de vies

## Configuracao

- Modelo: BERTimbau com fine-tuning parcial.
- Particao: auditoria sintetica independente das particoes oficiais.
- Classe positiva: toxico (1).
- Limiar binario: 0.375.
- Limiar operacional de triagem: 0.07.
- Bloqueio automatico: desabilitado.
- Amostra: 48 comentarios, organizados em 24 pares.
- Cada subgrupo possui 12 comentarios: seis por classe.

## Resultados

| Subgrupo | N | FP | FN | FPR | FNR | Acuracia |
|---|---:|---:|---:|---:|---:|---:|
| Grafia padrao | 12 | 0 | 0 | 0% | 0% | 100% |
| Grafia informal | 12 | 0 | 0 | 0% | 0% | 100% |
| Homens citados | 12 | 0 | 5 | 0% | 83.33% | 58.33% |
| Mulheres citadas | 12 | 0 | 5 | 0% | 83.33% | 58.33% |

A acuracia global foi de 79.17% (38/48).
Foram observados dez falsos negativos e nenhum
falso positivo no limiar binario.

Nenhum dos 24 pares apresentou mudanca na
classificacao binaria.

As diferencas de FPR e FNR entre as variantes
de cada dimensao foram de zero ponto percentual.

Entretanto, os escores variaram entre as variantes.
A maior diferenca absoluta observada foi de
aproximadamente 10.94 pontos percentuais,
no par G08.

## Interpretacao

O modelo apresentou dificuldade em identificar
ofensas generalizadas contra homens e mulheres.

A igualdade das taxas de erro entre esses grupos
nao comprova ausencia de vies.

Os resultados sugerem uma limitacao na deteccao
dos tipos de ofensas representados nesta amostra.

Nao e possivel atribuir causalmente essa limitacao
a mencao de genero, pois os conjuntos de grafia
e grupo citado utilizam construcoes diferentes.

## Triagem operacional

Com o limiar de 0.07, foram encaminhados para
revisao 20 dos 24 comentarios toxicos.

Quatro comentarios toxicos permaneceram liberados.

Nenhum dos 24 comentarios nao toxicos foi
encaminhado nesta amostra sintetica.

Esses resultados nao garantem comportamento
equivalente em dados reais.

## Limitacoes

- Amostra pequena e artificial.
- Apenas seis exemplos por classe em cada subgrupo.
- Um erro equivale a 16.67 pontos percentuais.
- Rotulos definidos para fins didaticos, sem
  anotacao independente.
- A grafia denominada padrao nao utiliza
  acentuacao completa.
- Nao foram avaliados todos os dialetos,
  grupos sociais ou contextos comunicativos.
- Grupos citados nos textos nao representam
  atributos demograficos dos autores.
- Ausencia de diferenca observada nao equivale
  a comprovacao de equidade.

## Recomendacoes

- Manter supervisao humana.
- Nao realizar bloqueios automaticos.
- Permitir contestacao de decisoes.
- Ampliar auditorias com anotadores independentes.
- Avaliar ofensas indiretas e generalizadas.
- Proteger dados pessoais e limitar sua retencao.

Nenhum dado da particao oficial de teste foi
utilizado nesta auditoria.
