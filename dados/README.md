# Dados e proveniência

Esta página é o contrato da etapa 02. **Nenhum conjunto foi baixado, tratado ou dividido na etapa 01.** Os dados brutos e processados ficam fora do Git.

| Conjunto | Uso | Fonte | Licença ou termos | Situação |
| --- | --- | --- | --- | --- |
| ToLD-Br | Toxicidade binária em português | [Repositório dos autores](https://github.com/joaoaleite/ToLD-Br) | CC BY-SA 4.0, conforme os autores; verificar a cópia utilizada | Regra de rótulo, identificadores e divisão pendentes |
| CIFAR-10 | Imagem permitida × fora da política | [Página dos autores](https://www.cs.toronto.edu/~kriz/cifar.html) | Confirmar e registrar termos da distribuição usada | Mapeamento definido; divisão e termos pendentes |
| Bots fictícios | Perceptron e MLP NumPy | Gerado pelo grupo | Autoria própria; documentar gerador | Geração e divisão pendentes |

## Contrato para a etapa 02

1. Registrar origem exata, versão, licença/termos, data de obtenção, tamanho e distribuição de classes de cada conjunto.
2. Documentar uma única regra de conversão dos votos de toxicidade do ToLD-Br para rótulo binário, antes do treino.
3. Tratar ou excluir identificadores pessoais. Não versionar textos reais, principalmente comentários ofensivos. Exemplos de demonstração devem ser sintéticos.
4. Separar treino, validação e teste antes de ajustar qualquer pré-processamento; manter duplicatas e quase duplicatas na mesma partição.
5. Preservar o teste oficial do CIFAR-10 e obter validação apenas do treino original. Usar `dominio/politica.py` para converter as classes originais.
6. Gerar bots sintéticos com posts por hora, idade da conta, seguidores e proporção de links; guardar a semente e a regra de geração.

O PDF sugere o ToLD-Br ao mesmo tempo que proíbe dados pessoais reais. A etapa 02 deve registrar explicitamente como essa exigência foi atendida, sem presumir que a licença pública elimina a obrigação de privacidade.
