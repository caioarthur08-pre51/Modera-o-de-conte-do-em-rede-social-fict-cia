"""Três roteiros por cor e três versões técnicas, após a porta da defesa."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from gerar_relatorios import pdfmetrics, rodape


SAIDA = Path(__file__).resolve().parent
TEMA = {
    "Amarelo": colors.HexColor("#8D6B00"),
    "Laranja": colors.HexColor("#B65A16"),
    "Azul": colors.HexColor("#16465B"),
}
ESCUR = colors.HexColor("#1B2C35")
CORPO = ParagraphStyle("fala", fontName="Arial", fontSize=10.2, leading=15.2, textColor=ESCUR, spaceAfter=11)
PEQ = ParagraphStyle("pequeno", parent=CORPO, fontSize=8.4, leading=12, spaceAfter=7)
TIT = ParagraphStyle("titulo", fontName="Arial-Bold", fontSize=18, leading=23, spaceAfter=13)
SUB = ParagraphStyle("sub", fontName="Arial-Bold", fontSize=11, leading=15, spaceBefore=8, spaceAfter=6)


DADOS = {
    "Amarelo": {
        "janela": "00:00–05:00 · Demonstração ao vivo",
        "pausas": "200 s de fala lenta + até 100 s para digitar, carregar modelos e resolver o caso.",
        "arquivos": [
            ("1. main.py", "44–78, 144–172", "Argumentos, inferência simultânea e fila."),
            ("2. dominio/fluxo_moderacao.py", "17–25, 61–123", "Hash do checkpoint, limiares, ações e motivos."),
            ("3. dominio/fila_revisao.py", "18–64", "Tabela SQLite, criação e resolução de caso."),
            ("4. modelos/cnn_tf.py", "156–212", "Mesmo RGB 32×32 e previsão do treino."),
        ],
        "comandos": [
            "python main.py demonstrar --texto \"Vocês são muito gentis hoje\" --imagem dados/amostras/imagens/gato_gerado.png",
            "python main.py fila listar",
            "python main.py fila decidir --id ID_EXIBIDO --decisao liberar",
            "python main.py fila listar --estado resolvido",
        ],
        "fala": [
            "Esta rede social fictícia aceita fotos de gatos, cães e aves. A ferramenta examina comentários em português e imagens para ajudar uma equipe humana de moderação. O conjunto de texto é o ToLD-Br, com 14.682 exemplos no treino, 3.158 na validação e 3.157 no teste. O CIFAR-10 fornece imagens neutras. A funcionalidade complementar é esta fila persistente: ela guarda apenas metadados de casos duvidosos, sem copiar o comentário nem a imagem.",
            "Agora envio um texto sintético novo junto com uma imagem neutra, sem notebook ou serviço externo. Neste checkout, o checkpoint BERT histórico não está disponível; por isso a demonstração usa uma LSTM TensorFlow reconstruída e calibrada na validação. Para o texto mostrado, ela retorna probabilidade tóxica perto de 0,185. Essa probabilidade fica abaixo do limiar binário 0,255, mas acima do limiar conservador de liberação 0,08. A classe exibida é não tóxica, porém a ação correta é revisar.",
            "A CNN recebe a imagem convertida para RGB de 32 por 32 pixels, como no treino. Para esta foto de gato, a probabilidade de classe permitida é aproximadamente 0,775. A confiança supera o limiar de revisão 0,633, então a ação é liberar. Se a CNN apontasse uma categoria fora da política, isso significaria somente que a foto não combina com uma rede de pets. Não estamos classificando conteúdo violento, explícito ou ilegal com o CIFAR-10.",
            "O caso textual já ganhou um identificador sintético. Abro a fila, mostro que está pendente e registro uma decisão humana de liberar. Em seguida mostro o estado resolvido. O banco SQLite armazena tipo, probabilidade, motivo, estado e decisão, mas não texto bruto. A aplicação verifica o hash dos pesos antes de usar os limiares. Nenhum comentário é bloqueado automaticamente: a precisão de validação exigida para isso não foi atingida. O moderador continua responsável pelos casos sinalizados.",
        ],
        "profunda": [
            "O domínio separa classificação de decisão. ToLD-Br fornece a classe tóxica por maioria de anotadores na mesma categoria; a divisão por grupos evita que quase duplicatas vazem entre treino e teste. A CNN usa CIFAR-10 com três classes de pets permitidas e sete fora do tema. O programa não transforma probabilidade em punição: conserva a previsão, aplica limiares obtidos na validação e só então escolhe a ação. A fila persistente é uma funcionalidade complementar verificável.",
            "Na linha de comando, argparse coleta texto e caminho de imagem. A função de domínio escolhe a LSTM porque o checkpoint BERT histórico está ausente. O pipeline salvo converte tokens em índices e padding como no treino; a sigmoide produz p de toxicidade. A previsão deste texto é cerca de 0,185. O limiar binário 0,255 serve à classificação, enquanto o limiar 0,08 serve à triagem com recall alvo. Por isso classe não tóxica e revisão podem coexistir sem contradição.",
            "A função de imagem abre o arquivo com Pillow, converte RGB, redimensiona para 32 por 32 e entrega valores de zero a 255; a camada Rescaling da CNN divide por 255 internamente. A saída sigmoide é p de foto permitida, aproximadamente 0,775 neste exemplo. A confiança é o máximo entre p e um menos p. Como ultrapassa 0,633, não há revisão. Uma classe fora da política significa apenas incompatibilidade temática; a CNN não foi treinada para detectar dano real.",
            "O UUID curto identifica o caso sem depender do conteúdo. SQLite impõe chave primária e estado pendente ou resolvido; a atualização só modifica casos ainda pendentes. O fluxo verifica SHA-256 do checkpoint contra a configuração, evitando limiares de pesos diferentes. O texto não chega ao banco. A decisão humana de liberar fica registrada; uma segunda decisão sobre o mesmo caso falha. A regra textual nunca bloqueia automaticamente, porque o conjunto de validação não atingiu a precisão alvo para bloqueio.",
        ],
        "perguntas": [
            ("Por que não bloquear o texto?", "A meta de precisão 0,90 com pelo menos 30 casos não foi atingida na validação; limiar superior operacional nulo."),
            ("Por que classe não tóxica vai à fila?", "Limiar binário 0,255 e limiar de liberação 0,08 têm funções diferentes."),
            ("Onde está a privacidade?", "fila_revisao.py:18–29 cria apenas colunas de metadados; não há coluna de conteúdo."),
        ],
        "fontes": "etapa09/limiares_lstm_tf.json; etapa09/limiar_imagem.json; README.md; testes/test_fluxo_etapa09.py",
    },
    "Laranja": {
        "janela": "05:00–08:30 · Fundamentos e visão",
        "pausas": "200 s de fala lenta + 10 s para abrir as curvas e o mapa de filtros.",
        "arquivos": [
            ("1. fundamentos/mlp_numpy.py", "63–73, 85–111", "Forward, derivada da camada oculta e passo."),
            ("2. fundamentos/ativacoes.py", "24–54", "Sigmoide, tanh, ReLU e derivadas."),
            ("3. modelos/cnn_tf.py", "70–106, 118–152", "Arquitetura, baseline MLP e aumento."),
            ("4. experimentos/etapa04_cnn_mlp.md", "1–11", "Tabela de validação e protocolo."),
        ],
        "comandos": [
            "Abrir experimentos/graficos/etapa03_curvas_ativacoes.png",
            "Abrir experimentos/graficos/etapa04_filtros_conv1.png",
        ],
        "fala": [
            "Nos fundamentos, implementamos perceptron e MLP em NumPy. O perceptron forma uma fronteira linear e acertou apenas metade dos quatro pontos XOR; a MLP com camada oculta acertou todos. Em mlp_numpy.py, o forward guarda ativações e pré-ativações para o backward. A saída com sigmoide e entropia cruzada produz um erro simples; depois a regra da cadeia leva esse erro às camadas ocultas. Um gradiente numérico confirmou a implementação com erro relativo máximo de 1,3 vezes dez elevado a menos nove.",
            "Também comparamos sigmoide, tanh e ReLU na detecção de bots a partir de atributos inteiramente sintéticos. Na validação, os F1 macro foram 0,9225, 0,9296 e 0,9296. A ReLU teve AUC 0,9742, pouco acima da tanh, e foi adotada nas camadas ocultas da CNN. Não afirmamos superioridade universal com uma única semente. A derivada da sigmoide pode ficar pequena quando satura; a ReLU mantém gradiente no lado positivo, mas zera no lado negativo.",
            "A CNN própria recebe imagem 32 por 32 RGB. Usa três convoluções com 32, 64 e 128 filtros, intercaladas com pooling, depois dropout e uma camada densa de 64 unidades. São 224.449 parâmetros. A primeira convolução tem 896 parâmetros, calculados por três vezes três vezes três vezes 32, mais 32 vieses. A MLP que achata pixels tem 401.665 parâmetros; sua primeira camada sozinha tem 393.344. Convolução compartilha filtros, enquanto a camada densa aprende pesos separados para cada pixel.",
            "Na validação, a CNN sem aumento alcançou F1 macro 0,8323; a MLP, 0,6691. Recorte, ruído e compressão JPEG simulam repostagens somente durante o treino. A CNN com esse aumento obteve 0,8321, portanto não houve ganho observável de F1 nesta execução. O gráfico mostra as curvas; os filtros e mapas visualizam o que as convoluções respondem. O Grad-CAM da etapa final destaca regiões ligadas ao escore de um erro, mas não prova compreensão causal da imagem.",
        ],
        "profunda": [
            "O perceptron calcula uma transformação afim seguida de ativação, então sua fronteira é linear e não separa XOR. A MLP aplica uma composição de camadas e cria regiões de decisão não lineares. Em forward, o código mantém listas A e Z; em backward, a saída sigmoide com entropia cruzada gera delta igual a previsão menos rótulo, dividido pelo lote. A camada oculta recebe delta da próxima camada multiplicado por pesos transpostos e pela derivada da ativação. Diferenças finitas verificaram o gradiente com erro 1,3×10⁻⁹.",
            "Na tarefa de bots sintéticos, sigmoide, tanh e ReLU compartilharam dados e configuração. F1 macro foi 0,9225, 0,9296 e 0,9296; AUC da ReLU foi 0,9742. A sigmoide e a tanh saturam em entradas extremas, reduzindo derivadas. A ReLU vale máximo entre zero e z; no semieixo positivo sua derivada é um, preservando sinal de gradiente. Ela também pode criar neurônios inativos no semieixo negativo. Uma execução por ativação limita conclusões estatísticas.",
            "A primeira Conv2D aprende 32 filtros compartilhados de três por três em três canais: 3×3×3×32+32=896 pesos. Com padding same, o mapa mantém 32 por 32 antes do pooling; com valid cairia para 30 por 30. Três pares convolução-pooling comprimem mapas até 4 por 4 por 128. Flatten e Dense de 64 recebem 2.048 ativações. Total: 224.449 parâmetros, contra 401.665 da MLP sobre pixels achatados. O compartilhamento espacial explica a diferença.",
            "A CNN sem aumento obteve F1 macro 0,8323 na validação, versus 0,6691 da MLP; aumento com recorte, ruído e JPEG deu 0,8321. O resultado não sustenta vantagem do aumento neste conjunto e seed. O pipeline garante que transformações aleatórias só afetem o treino. Os filtros da primeira camada podem ser vistos diretamente; Grad-CAM agrega gradientes na última convolução para destacar áreas relacionadas ao escore. Esse mapa é uma pista diagnóstica, não uma justificativa causal suficiente.",
        ],
        "perguntas": [
            ("Onde está o gradiente oculto?", "mlp_numpy.py:98–100; pesos transpostos propagam dA e derivada da ativação produz dZ."),
            ("E sem padding?", "Em uma convolução 3×3 de stride 1, 32×32 vira 30×30 antes do pooling."),
            ("Mudança ao vivo?", "Em cnn_tf.py:70, variar dropout_conv; explicar que requer novo treino e avaliação."),
        ],
        "fontes": "experimentos/resultados.csv; etapa04_cnn_mlp.md; fundamentos/README.md; relatorio_tecnico.pdf",
    },
    "Azul": {
        "janela": "08:30–12:00 · Texto, ética e estudo de caso",
        "pausas": "200 s de fala lenta + 10 s para abrir a matriz de confusão e concluir.",
        "arquivos": [
            ("1. dados/pipeline_textual.py", "22–37, 50–112", "Tokenização, vocabulário e padding."),
            ("2. modelos/lstm_tf.py", "8–56", "Embedding, LSTM, dropout e saída."),
            ("3. modelos/bert.py", "25–79", "Zero, congelado e fine-tuning parcial."),
            ("4. avaliacao/limiares.py", "9–103", "Calibração exclusiva na validação."),
            ("5. MODEL_CARD.md", "105–190, 226–259, 388–410", "Teste final, auditoria e demo."),
        ],
        "comandos": [
            "Abrir relatorios/relatorio_tecnico.pdf, páginas 6–10",
            "Abrir experimentos/graficos/comparativo_f1_toxica.png",
        ],
        "fala": [
            "O pipeline textual normaliza, tokeniza, monta vocabulário somente no treino e aplica padding. A LSTM usa embedding de 128 dimensões, 64 unidades e dropout 0,3; há versões TensorFlow e PyTorch. Na validação, seus F1 da classe tóxica foram 0,4030 e 0,4102. A LSTM preserva informação por portões, mas ainda precisa comprimir a sequência. O Transformer BERTimbau usa atenção para relacionar palavras distantes e foi comparado em três estratégias de transferência.",
            "Com o mesmo texto e divisão, BERT aleatório teve F1 tóxica zero no limiar 0,5; encoder congelado, 0,3736; ajuste das duas últimas camadas, 0,5686. No teste final histórico, o BERT ajustado chegou a F1 tóxica 0,5973 e AUC 0,8577. O checkpoint desse experimento não está neste repositório local, então a demonstração usa outra LSTM, treinada duas vezes com F1 de teste 0,5100 em ambas. Não misturamos os pesos nem as calibrações.",
            "Acurácia pode esconder erros porque a classe tóxica é minoritária: no teste há 611 tóxicos em 3.157 comentários. A matriz do BERT é 2.274 verdadeiros negativos, 272 falsos positivos, 235 falsos negativos e 376 verdadeiros positivos. Para triagem, liberar abaixo de 0,07 enviou 1.787 casos à revisão no teste. Não houve bloqueio automático textual. A auditoria de 48 frases sintéticas não demonstrou equidade populacional; cinco de seis exemplos tóxicos em cada subgrupo de gênero citado foram perdidos.",
            "No caso de dez milhões de comentários por dia, a média é cerca de 116 por segundo; picos são maiores. O BERT teve F1 maior que as LSTMs originais, mas o checkpoint ocupa cerca de 416 mebibytes. Latências medidas em T4 com entrada preparada não incluem tokenização nem fila, logo não garantem capacidade real. Recomendamos triagem em camadas, BERT para casos prioritários e revisão humana dos incertos. Falsos positivos restringem fala legítima; falsos negativos deixam ofensas passar. É preciso medir carga e viés antes de produzir.",
        ],
        "profunda": [
            "O vocabulário textual é ajustado apenas no treino para evitar vazamento; tokenização transforma símbolos em IDs e padding cria comprimento fixo. Embedding mapeia cada ID para 128 números. A LSTM de 64 unidades usa portões de entrada, esquecimento e saída para modular a memória da sequência; TensorFlow e PyTorch implementam a mesma tarefa, mas inicializações diferentes limitam comparação causal. F1 tóxica de validação foi 0,4030 e 0,4102. A autoatenção do BERT relaciona tokens diretamente, inclusive distantes.",
            "A estratégia aleatória constrói o encoder sem pesos pré-treinados e marcou F1 tóxica zero no limiar 0,5. Congelar o encoder atualiza só 1.538 parâmetros da cabeça e rendeu 0,3736. O fine-tuning libera as duas últimas camadas, atualiza 14.177.282 parâmetros e rendeu 0,5686. Taxa alta pode apagar representações prévias. No teste, F1 do BERT foi 0,5973. Seu checkpoint original não foi fornecido; a LSTM reconstruída para a demo teve F1 0,5100 e não é o mesmo experimento.",
            "Com 611 positivos entre 3.157 textos de teste, acurácia sozinha favorece a classe majoritária. A matriz BERT [[2274,272],[235,376]] mostra 272 alarmes falsos e 235 tóxicos perdidos. O limiar binário 0,375 mede classificação; 0,07 é o corte operacional para liberar com recall alvo. Isso colocou 1.787 casos na fila e bloqueou zero automaticamente. A auditoria de pares sintéticos examinou dialeto e grupos citados, mas sua pequena amostra não permite inferir equidade para usuários reais.",
            "Dez milhões ao dia divididos por 86.400 segundos são 115,7 por segundo em média. A latência de laboratório do BERT, 11,303 milissegundos na T4, usa entrada preparada e não inclui tokenização, rede, fila ou variância dos picos. Logo, não se deriva custo de produção por multiplicação simples. Uma arquitetura de estudo usa triagem mais barata, BERT para ambiguidade e humano para decisões sensíveis. O limiar deve refletir custos distintos de falso positivo e falso negativo e ser auditado por grupo.",
        ],
        "perguntas": [
            ("Por que a LSTM ajuda frases longas?", "Portões controlam o estado de memória; ainda há perda de contexto em sequências extensas."),
            ("O que muda com atenção?", "Cada token pode ponderar diretamente outros tokens, sem passar por todos os passos sequenciais."),
            ("Por que F1 e não só acurácia?", "Classe tóxica é minoritária; matriz [[2274,272],[235,376]] expõe FP e FN."),
        ],
        "fontes": "etapa05_lstm.md; etapa06_bert.md; etapa08/bert_metricas_teste.json; MODEL_CARD.md",
    },
}


def par(texto, estilo=CORPO):
    return Paragraph(texto, estilo)


def mapear_arquivos(dados, cor):
    celula = ParagraphStyle("celula", parent=PEQ, fontSize=7.7, leading=10)
    cabecalho = ParagraphStyle("cabecalho", parent=celula, fontName="Arial-Bold", textColor=colors.white)
    t = Table(
        [[par("Ordem / arquivo", cabecalho), par("Linhas", cabecalho), par("O que explicar", cabecalho)]]
        + [[par(str(c), celula) for c in linha] for linha in dados["arquivos"]],
        colWidths=[178, 84, 230], hAlign="LEFT",
    )
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), cor),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F4F6")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C7D1D6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def gerar(cor_nome, aprofundado=False):
    dados = DADOS[cor_nome]
    cor = TEMA[cor_nome]
    titulo = ("Defesa oral com embasamento aprofundado - " if aprofundado else "Defesa oral - ") + cor_nome
    nome = f"{titulo}.pdf"
    titulo_estilo = ParagraphStyle("titulo_cor", parent=TIT, textColor=cor)
    sub_estilo = ParagraphStyle("sub_cor", parent=SUB, textColor=cor)
    conteudo = [Spacer(1, 27), par(titulo, titulo_estilo),
        par(dados["janela"] + "<br/>" + dados["pausas"], PEQ),
        par("<b>Fala cronometrada em quatro blocos de 50 segundos.</b> A versão aprofundada substitui a fala simples; não se soma a ela.", PEQ)]
    for i, fala in enumerate(dados["profunda"] if aprofundado else dados["fala"], 1):
        conteudo.extend([par(f"Bloco {i} · {50*(i-1)}–{50*i} s", sub_estilo), par(fala)])
    conteudo.extend([PageBreak(), Spacer(1, 27), par("Arquivos, comandos e arguição", titulo_estilo),
                     mapear_arquivos(dados, cor), Spacer(1, 12)])
    conteudo.append(par("Sequência de apresentação", sub_estilo))
    for comando in dados["comandos"]:
        conteudo.append(par(comando.replace("&", "&amp;").replace("<", "&lt;"), PEQ))
    conteudo.append(par("Perguntas de arguição para qualquer integrante", sub_estilo))
    for pergunta, resposta in dados["perguntas"]:
        conteudo.append(par(f"<b>{pergunta}</b> {resposta}", PEQ))
    conteudo.append(par("Os quatro integrantes devem estar presentes nos 8 minutos finais. Cada um responde ao menos uma pergunta sorteada. As três cores dividem apenas os 12 minutos iniciais.", PEQ))
    conteudo.append(par(f"Fontes verificadas: {dados['fontes']}.", PEQ))
    destino = SAIDA / nome
    doc = SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=48, rightMargin=48, topMargin=52, bottomMargin=48)
    doc.build(conteudo, onFirstPage=lambda c,d: rodape(c,d,cor_nome), onLaterPages=lambda c,d: rodape(c,d,cor_nome))
    return destino


if __name__ == "__main__":
    for cor_nome in TEMA:
        print(gerar(cor_nome))
        print(gerar(cor_nome, aprofundado=True))
