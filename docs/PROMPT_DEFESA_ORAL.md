# Prompt de preparação da defesa oral

Este prompt foi definido **depois** de aprovados o código, os 117 testes, o
relatório de experimentos e o relatório técnico de 10 páginas. Use-o somente
com a versão final do repositório e atualize as linhas se o código mudar.

> Você é um orientador técnico de defesa oral de Deep Learning. Leia, antes de
> escrever, o PDF do professor `Trabalho_Final_-_Deep_Learning_e_Machine_Learning.pdf`
> (seções 7–9), `README.md`, `docs/MATRIZ_REQUISITOS.md`,
> `relatorios/relatorio_tecnico.pdf`, `relatorios/relatorio_experimentos.pdf`,
> `MODEL_CARD.md`, `experimentos/resultados.csv`, os JSONs de `experimentos/etapa08/`
> e `experimentos/etapa09/`, `main.py`, `dominio/`, `fundamentos/`, `modelos/` e
> `avaliacao/`. Execute os testes e a demonstração local. Não use números,
> exemplos, funções, linhas ou decisões que não constem desses artefatos.
>
> Prepare **três roteiros em PDF**, identificados somente por **amarelo,
> laranja e azul**, e três PDFs companheiros com o mesmo conteúdo e ordem,
> acrescentando o fundamento técnico estritamente necessário ao tempo de cada
> fala. Cada roteiro deve conter aproximadamente 200 segundos de fala lenta,
> além das pausas operacionais indicadas. Não atribua cores a pessoas.
>
> A defesa exigida pelo professor dura cerca de 20 minutos: **5 minutos de
> demonstração** com uma imagem neutra e um texto sintético novos; **7 minutos
> de apresentação técnica e estudo de caso**; **8 minutos de arguição
> individual**. Os três roteiros cobrem os primeiros 12 minutos. Os **quatro
> integrantes** devem estar presentes e cada um responder ao menos uma
> pergunta na arguição. Indique uma sequência de arquivos, funções e linhas
> exatas do código em cada roteiro e confirme os números com o código final.
>
> Diferencie explicitamente os resultados históricos do BERTimbau, cujo
> checkpoint não está neste checkout, da LSTM TensorFlow reconstruída para a
> demonstração. Cite partição, limiar e fonte de cada métrica. Não afirme
> desempenho de produção a partir da latência medida na GPU T4. Não chame
> `fora_da_politica` de imagem nociva. Mostre por que o bloqueio automático de
> texto ficou desligado. Inclua questões que o professor pode sortear sobre
> XOR, retropropagação, padding, LSTM, atenção, fine-tuning, matriz de
> confusão, Grad-CAM, viés e alteração de hiperparâmetro.
>
> Antes de finalizar, valide: PDF técnico com 8–12 páginas; quatro produtos
> existentes; todos os comandos e arquivos citados; seis PDFs legíveis;
> nenhuma fala especulativa; participação dos quatro na arguição.

## Fontes congeladas para esta versão

- `relatorios/relatorio_tecnico.pdf` — 10 páginas.
- `relatorios/relatorio_experimentos.pdf` — 4 páginas.
- `experimentos/etapa09/reproducao_duas_execucoes.json` — diferença de F1 de
  teste de 0,0 ponto percentual nas duas execuções da LSTM demo.
- `experimentos/etapa08/bert_metricas_teste.json` e
  `cnn_metricas_teste.json` — avaliação final histórica.
- `testes/` — 117 testes aprovados neste ambiente.
