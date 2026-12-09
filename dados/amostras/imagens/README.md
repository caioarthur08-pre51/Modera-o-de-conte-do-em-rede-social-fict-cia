# Imagens novas para a demonstração

Coloque aqui fotos **novas, neutras e sem pessoas** (ex.: o gato ou o cachorro de um integrante, um carro na rua, um avião de brinquedo), em `.jpg` ou `.png`. Não use imagens do CIFAR-10 nem fotos com rostos, placas legíveis ou documentos.

Sugestão de nomes (o nome indica a classe esperada pela política fictícia):

- `permitida_gato_01.jpg`, `permitida_cao_01.jpg`, `permitida_ave_01.jpg`
- `fora_carro_01.jpg`, `fora_aviao_01.jpg`, `fora_navio_01.jpg`

Ao rodar `python main.py treinar --modelo cnn`, cada foto é classificada com `prever_imagem` e o resultado vai para `experimentos/etapa04_exemplos_demo.csv`. O script também compara a **confiança média** nessas fotos com a da validação do CIFAR-10. Esperamos confiança menor nas fotos novas: são de alta resolução, reduzidas para 32×32, com enquadramento e iluminação diferentes (fora da distribuição). Registre essa comparação no relatório.
