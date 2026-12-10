# Imagens novas para a demonstração

As imagens desta pasta são **novas, neutras e sem pessoas**. Não vêm do CIFAR-10 e não têm rostos, placas legíveis nem documentos.

Exemplos disponíveis (o rótulo esperado é definido pela política fictícia, não pela predição):

- `gato_gerado.png` — permitida.
- `carro_gerado.png` — fora da política.

As duas fotos foram geradas em 10/12/2026 para esta demonstração, sem pessoas e sem conteúdo explícito. O gato aparece sozinho em um sofá; o carro, estacionado em uma rua residencial. São exemplos sintéticos de imagem, não amostras de treino ou validação.

Ao rodar `python main.py treinar --modelo cnn`, o script usa o mesmo carregamento e pré-processamento de `prever_imagem` e grava as probabilidades em `experimentos/etapa04_exemplos_demo.csv`. Ele também compara a **confiança média** desses dois exemplos com a da validação do CIFAR-10. A comparação é exploratória: duas imagens não bastam para afirmar uma taxa de erro ou uma tendência geral fora da distribuição.
