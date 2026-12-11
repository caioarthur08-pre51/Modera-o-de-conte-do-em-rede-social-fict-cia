"""Gera os dois PDFs da entrega a partir dos resultados versionados.

Dependência de autoria documental: reportlab (somente para gerar PDFs).
Execute: python relatorios/gerar_relatorios.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


RAIZ = Path(__file__).resolve().parents[1]
SAIDA = Path(__file__).resolve().parent
AZUL = colors.HexColor("#16465B")
AZUL_CLARO = colors.HexColor("#E8F1F5")
CINZA = colors.HexColor("#536875")
FONTES = Path("C:/Windows/Fonts")
if (FONTES / "arial.ttf").exists():
    NORMAL, NEGRITO = FONTES / "arial.ttf", FONTES / "arialbd.ttf"
else:
    FONTES = Path("/usr/share/fonts/truetype/dejavu")
    NORMAL, NEGRITO = FONTES / "DejaVuSans.ttf", FONTES / "DejaVuSans-Bold.ttf"
pdfmetrics.registerFont(TTFont("Arial", NORMAL))
pdfmetrics.registerFont(TTFont("Arial-Bold", NEGRITO))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold")

TITULO = ParagraphStyle("titulo", fontName="Arial-Bold", fontSize=18, leading=23, textColor=AZUL, spaceAfter=12)
SUB = ParagraphStyle("sub", fontName="Arial-Bold", fontSize=12, leading=16, textColor=AZUL, spaceBefore=12, spaceAfter=7)
CORPO = ParagraphStyle("corpo", fontName="Arial", fontSize=9.2, leading=13.5, textColor=colors.HexColor("#1B2C35"), spaceAfter=7, alignment=TA_LEFT)
PEQUENO = ParagraphStyle("pequeno", parent=CORPO, fontSize=7.9, leading=11, textColor=CINZA)
CAB = ParagraphStyle("cab", fontName="Arial-Bold", fontSize=8.2, leading=11, textColor=colors.white)
CEL = ParagraphStyle("cel", fontName="Arial", fontSize=7.9, leading=10.6, textColor=colors.HexColor("#1B2C35"))


def p(texto, pequeno=False):
    return Paragraph(texto, PEQUENO if pequeno else CORPO)


def h(texto):
    return Paragraph(texto, SUB)


def tabela(cabecalho, linhas, larguras=None):
    dados = [[Paragraph(str(c), CAB) for c in cabecalho]]
    dados += [[Paragraph(str(c), CEL) for c in linha] for linha in linhas]
    t = Table(dados, colWidths=larguras, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), AZUL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, AZUL_CLARO]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B7C8D0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def figura(nome, largura=440, altura=235):
    caminho = RAIZ / "experimentos" / "graficos" / nome
    img = Image(str(caminho), width=largura, height=altura)
    return img


def rodape(canvas, doc, nome):
    canvas.saveState()
    w, h0 = A4
    canvas.setStrokeColor(colors.HexColor("#B7C8D0"))
    canvas.line(48, h0 - 40, w - 48, h0 - 40)
    canvas.setFont("Arial", 7)
    canvas.setFillColor(CINZA)
    canvas.drawString(48, h0 - 32, "UNI-CET / DEEP LEARNING E MACHINE LEARNING")
    canvas.drawString(48, 33, f"Grupo Tema 5 · {nome}")
    canvas.drawRightString(w - 48, 33, f"Página {doc.page}")
    canvas.restoreState()


def pagina(story, titulo, itens):
    if story:
        story.append(PageBreak())
    story.append(Spacer(1, 32))
    story.append(Paragraph(titulo, TITULO))
    story.extend(itens)


def gerar_tecnico():
    s = []
    pagina(s, "Moderação de conteúdo em rede social fictícia", [
        p("<b>Relatório técnico AV3 · Tema 5 · 11/12/2026</b>", True),
        h("Apresentação do projeto"),
        p("<b>Equipe:</b> Caio Rocha, Guilherme Almeida, Letícia Costa e Larissa Costa. A aplicação de linha de comando combina classificação de toxicidade textual, classificação de imagens segundo uma política temática fictícia e fila persistente de revisão humana."),
        p("<b>Política de imagens:</b> a rede aceita fotografias de gatos, cães e aves. As outras classes do CIFAR-10 são apenas <i>fora da política</i>; essa categoria não indica violência, nudez ou ilegalidade. Para texto, a classe positiva é toxicidade."),
        p("<b>Complementar implementada:</b> fila SQLite de revisão de casos incertos, com ID sintético, probabilidade, motivo, estado e decisão humana. Não armazena o comentário nem a imagem. Bots sintéticos e similaridade de embeddings são experimentos de apoio, não punição automática."),
        p("<b>Produtos:</b> repositório Git com README e requisitos, testes automatizados, relatório de experimentos separado e este PDF técnico. A demonstração usa exemplos sintéticos e neutros, sem notebook nem serviço externo."),
        h("Resumo dos resultados"),
        tabela(["Tarefa / modelo", "Partição final", "F1 da classe positiva", "AUC"], [
            ["Toxicidade · BERTimbau", "Teste (3.157)", "0,5973", "0,8577"],
            ["Toxicidade · LSTM demo", "Teste (3.157)", "0,5100", "0,7731"],
            ["Imagem · CNN", "Teste (10.000)", "0,7719", "0,9302"],
        ], [190, 104, 108, 90]),
        p("Fontes: <font color='#16465B'>experimentos/etapa08/*_metricas_teste.json</font> e <font color='#16465B'>experimentos/etapa09/lstm_tf_demo_resultado.json</font>. Os modelos executam tarefas diferentes; os F1 não são comparáveis entre imagem e texto.", True),
    ])
    pagina(s, "1. Dados, rótulos e divisões", [
        h("Textos"),
        p("ToLD-Br, revisão fixada pelo commit 6b325d2 e SHA-256 conferido no download. Rótulo tóxico: ao menos dois dos três anotadores marcaram uma mesma categoria. Perfis, URLs, e-mails e telefones são substituídos; sequências de documentos são excluídas. Textos iguais ou quase iguais são agrupados antes da divisão."),
        tabela(["Partição", "Não tóxicos", "Tóxicos", "Total"], [["Treino", "11.840", "2.842", "14.682"], ["Validação", "2.550", "608", "3.158"], ["Teste", "2.546", "611", "3.157"]], [130, 120, 115, 110]),
        h("Imagens"),
        p("CIFAR-10: 45.000 imagens de treino, 5.000 de validação estratificada e 10.000 do teste oficial. O rótulo é 1 para gato, cão e ave; 0 para as sete demais classes. A entrada de inferência vira RGB 32×32; a escala 1/255 está dentro da CNN."),
        h("Integridade metodológica"),
        p("Vocabulário, pesos e limiares são ajustados usando treino e validação, sem consultar o teste. A configuração operacional inclui SHA-256 do checkpoint. Os CSVs com comentários e o vocabulário derivado não são publicados no Git; há comandos de regeneração."),
        p("Fontes: dados/README.md; dados/texto_toldbr.py; dados/imagens_cifar10.py; dados/divisoes/*.csv; experimentos/etapa09/*.json.", True),
    ])
    pagina(s, "2. Mapa da ementa para o código", [
        tabela(["Item", "Módulo e função", "Evidência"], [
            ["3.1", "fundamentos/perceptron_numpy.py; mlp_numpy.py; ativacoes.py; gradiente_numerico.py", "XOR, bots sintéticos, funções e gradiente numérico em etapa03_*"],
            ["3.2", "modelos/cnn_tf.py: construir_cnn, aumentar, prever_imagem", "CNN × MLP, filtros e mapas; etapa04_* e etapa08/cnn_*"],
            ["3.3", "dados/pipeline_textual.py; modelos/lstm_tf.py, lstm_torch.py e bert.py", "LSTM × encoder Transformer, etapa05_lstm.md e etapa06_bert.md"],
            ["3.4", "treino/treinar_bert.py; modelos/embeddings.py; treino/treinar_lstm.py", "Aleatório × congelado × fine-tuning; similaridade; TF × PyTorch"],
            ["3.5", "avaliacao/metricas.py, limiares.py, interpretacao_*.py, vies.py", "Teste final, curvas ROC/PR, erros, Grad-CAM, auditoria e Model Card"],
            ["Tema 5", "dominio/fluxo_moderacao.py; fila_revisao.py; main.py", "Inferência ao vivo e decisão humana persistente"],
        ], [50, 242, 200]),
        h("Leitura didática"),
        p("main.py interpreta argumentos; dados/ define rótulos e pré-processamento; modelos/ calcula probabilidades; dominio/ toma a decisão segundo limiares de validação; avaliacao/ mede erros; treino/ registra as execuções. Essa divisão mantém cada função explicável durante a defesa."),
        p("A matriz detalhada, com caminhos e nomes executáveis, está em docs/MATRIZ_REQUISITOS.md.", True),
    ])
    pagina(s, "3. Fundamentos e retropropagação", [
        p("O perceptron calcula z=Wx+b e aplica uma ativação. Sua fronteira linear não separa XOR: obteve 50% em quatro pontos. A MLP 2–4–1 com tanh obteve 100% no mesmo experimento. Ambos foram implementados em NumPy."),
        h("Derivação resumida"),
        p("Para uma camada l: z(l)=W(l)a(l−1)+b(l), a(l)=g(z(l)). Na saída, δ(L)=∂L/∂a(L) ⊙ g′(z(L)). Na camada oculta, δ(l)=[W(l+1)ᵀδ(l+1)] ⊙ g′(z(l)). Então ∂L/∂W(l)=δ(l)a(l−1)ᵀ e ∂L/∂b(l)=δ(l). O passo de gradiente subtrai η vezes essas derivadas."),
        p("A verificação por diferenças finitas em fundamentos/gradiente_numerico.py encontrou erro relativo máximo de 1,3×10⁻⁹, abaixo de 10⁻⁶. Esse teste detecta erros de sinal, dimensão e derivada sem depender da curva de treino."),
        h("Ativações nos bots sintéticos"),
        tabela(["Ativação", "Acurácia", "F1 macro", "AUC"], [["Sigmoide", "0,9289", "0,9225", "0,9674"], ["tanh", "0,9356", "0,9296", "0,9730"], ["ReLU", "0,9356", "0,9296", "0,9742"]], [130, 110, 110, 110]),
        p("A ReLU foi escolhida para as camadas ocultas da CNN por gradiente menos saturado no lado positivo e AUC ligeiramente maior no ensaio; a diferença observada é pequena e vem de uma semente. A saída binária usa sigmoide.", True),
    ])
    pagina(s, "4. Visão: CNN, aumento e erros", [
        p("A CNN recebe 32×32×3 e usa Rescaling, Conv 32/64/128 com filtros 3×3 e ReLU, três MaxPool 2×2, Dropout 0,25, Flatten, Dense 64, Dropout 0,5 e saída sigmoide. Total: 224.449 parâmetros. Primeira convolução: 3×3×3×32+32=896 parâmetros. Sem padding, um mapa 32×32 vira 30×30 antes do pooling."),
        p("A MLP baseline achata 3.072 pixels e contém 401.665 parâmetros; sua primeira Dense de 128 tem 393.344. O compartilhamento dos filtros explica a economia de parâmetros e o melhor F1 macro na validação (0,8323 contra 0,6691)."),
        tabela(["Execução", "F1 macro val.", "AUC", "Tempo treino"], [["CNN sem aumento", "0,8323", "0,9313", "65,2 s"], ["MLP sem aumento", "0,6691", "0,7907", "40,1 s"], ["CNN com aumento", "0,8321", "0,9268", "181,4 s"]], [190, 100, 90, 110]),
        p("Recorte, ruído e compressão JPEG simulam repostagens somente no treino. Nesta execução, o aumento não melhorou F1. Os filtros e mapas da primeira convolução e o Grad-CAM de acertos/erros estão nos gráficos; saliência indica regiões associadas à pontuação, sem provar causalidade."),
        figura("etapa04_filtros_conv1.png", 400, 170),
        p("Fonte: experimentos/etapa04_cnn_mlp.md e experimentos/graficos/etapa04_*.", True),
    ])
    pagina(s, "5. Linguagem e transferência", [
        p("O pipeline textual normaliza, tokeniza, constrói vocabulário só no treino e aplica padding/truncamento. A LSTM usa Embedding 128, 64 unidades e Dropout 0,3; saída sigmoide. As implementações TensorFlow e PyTorch têm cerca de 2,61 milhões de parâmetros. Portões da LSTM preservam informação por mais passos que uma RNN simples, embora textos longos ainda sejam difíceis."),
        p("O encoder BERTimbau usa atenção para relacionar tokens mesmo distantes. Foram comparados: inicialização aleatória, encoder congelado com cabeça treinável e fine-tuning parcial das duas últimas camadas. O BERTimbau Base tem 108.924.674 parâmetros no total; no ajuste parcial, 14.177.282 treináveis. Treino: 3 épocas, lote 16, máximo 128 tokens, AdamW e seed 42."),
        tabela(["Estratégia", "Treináveis", "F1 tóxica val.", "Tempo"], [["BERT aleatório", "108.924.674", "0,0000", "405,1 s"], ["BERT congelado", "1.538", "0,3736", "115,2 s"], ["BERT fine-tuning", "14.177.282", "0,5686", "157,4 s"]], [166, 102, 116, 108]),
        p("No limiar 0,50, a inicialização aleatória previu apenas a classe majoritária; o ajuste parcial foi melhor. Congelar camadas reduz custo de atualização; uma taxa de aprendizagem alta pode destruir representações pré-treinadas. A comparação tem uma semente e taxas de aprendizagem distintas."),
        p("Fontes: experimentos/etapa05_lstm.md; etapa06_bert.md; resultados.csv; modelos/bert.py.", True),
    ])
    pagina(s, "6. Comparações e curvas", [
        tabela(["Modelo · validação", "F1 tóxica", "AUC", "Latência*"], [["LSTM TensorFlow", "0,4030", "0,7088", "16,959 ms"], ["LSTM PyTorch", "0,4102", "0,7218", "0,954 ms"], ["BERT congelado", "0,3736", "0,7928", "11,363 ms"], ["BERT fine-tuning", "0,5686", "0,8453", "11,303 ms"]], [195, 100, 85, 112]),
        p("* Medições originais na GPU T4 com entrada preparada e modelo carregado; não incluem tokenização, download ou carregamento. Procedimentos e frameworks diferem. Esses números não estimam diretamente capacidade de produção."),
        figura("comparativo_f1_toxica.png", 425, 225),
        p("A LSTM TensorFlow e a PyTorch foram treinadas na mesma tarefa, mas inicializações e execução distintas impedem atribuir a pequena diferença de F1 ao framework. As curvas de perda em experimentos/graficos/lstm_*_loss.png mostram sobreajuste. O fine-tuning parcial teve o maior F1 e AUC textual na validação."),
        p("Experimento de embeddings: cosseno de vetores BERTimbau para pares sintéticos e PCA 2D. Similaridade pode sinalizar quase duplicatas; não demonstra coordenação entre contas.", True),
    ])
    pagina(s, "7. Teste final e política operacional", [
        tabela(["Modelo · teste", "Acurácia", "F1 macro", "F1 positiva", "AUC"], [["BERTimbau · tóxico", "0,8394", "0,7485", "0,5973", "0,8577"], ["CNN · permitida", "0,8614", "0,8362", "0,7719", "0,9302"], ["LSTM demo · tóxico", "0,7979", "0,6913", "0,5100", "0,7731"]], [152, 86, 85, 88, 81]),
        p("BERT: matriz [[2274,272],[235,376]] no teste com limiar binário 0,375. CNN: [[6269,731],[655,2345]] com limiar 0,5. Os limiares foram fixados na validação. O teste não foi usado para escolher pesos ou limiares."),
        h("Triagem e revisão"),
        p("No BERT, liberar se p(tóxico)&lt;0,07; demais casos vão à revisão. Nenhum limiar cumpriu a meta de 90% de precisão com 30 sinalizados para bloqueio automático. No teste: 1.370 liberados, 1.787 revisados, 0 bloqueados; 46 comentários tóxicos foram liberados. A fila seria grande."),
        p("O checkpoint BERT original não foi disponibilizado neste checkout. Para a demonstração foi treinada uma LSTM TensorFlow nova, com early stopping. Seu limiar de liberação é 0,08 e o binário F1 é 0,255; no teste, 813 liberados e 2.344 revisados. Essas métricas pertencem ao novo checkpoint, não ao BERT."),
        p("Na CNN, confiança máxima abaixo de 0,632745 entra na fila: exatamente 500/5.000 imagens da validação. A taxa de erro nesse grupo foi 48,6%, contra 10,31% nas demais. As imagens fora da política com maior confiança são restritas pela regra temática, sem alegar nocividade."),
        p("Fontes: experimentos/etapa08/limiares_moderacao.json, *_metricas_teste.json; experimentos/etapa09/*.json.", True),
    ])
    pagina(s, "8. Interpretação, erros e ética", [
        p("Falsos positivos textuais podem retirar fala legítima ou sobrecarregar a revisão; falsos negativos deixam comentários ofensivos passar. Na CNN, um falso positivo da classe permitida deixa passar uma foto fora do tema, e um falso negativo restringe uma foto de pet. As consequências são diferentes e exigem limiares próprios."),
        p("A interpretação textual examina tokens e exemplos sintéticos de falsos positivos; atenção não é explicação causal. O Grad-CAM da CNN mostra regiões relevantes para a pontuação, mas não certifica compreensão semântica. Erros são descritos em experimentos/etapa08/ANALISE_INTERPRETACOES.md."),
        p("A auditoria usa 48 frases sintéticas em 24 pares controlados: grafia padrão/informal e menção a homens/mulheres. Não houve mudança de classe dentro dos pares, porém cinco de seis exemplos tóxicos em cada subgrupo de gênero citado foram perdidos. Amostra pequena não sustenta uma conclusão populacional de ausência de viés."),
        p("O Model Card limita o uso à demonstração acadêmica. Não recomenda bloqueio de usuários, punição autônoma, vigilância nem inferência de atributos sensíveis. Uma aplicação real exigiria avaliação adicional, revisão humana, contestação de decisões, monitoramento de deriva e proteção dos dados."),
        p("Fonte: MODEL_CARD.md; experimentos/etapa08/ANALISE_AUDITORIA.md; ANALISE_INTERPRETACOES.md.", True),
    ])
    pagina(s, "9. Estudo de caso: dez milhões por dia", [
        p("Dez milhões de comentários por dia equivalem a 10.000.000/86.400 ≈ 115,7 por segundo em média. Picos podem ser muito maiores. Os valores de latência medidos (LSTM PyTorch 0,954 ms e BERT 11,303 ms) vieram da T4, com entradas já preparadas; não incluem tokenização, transferência, fila, rede ou replicação. Não se deve multiplicá-los diretamente para prometer capacidade operacional ou custo monetário."),
        p("A validação indica F1 tóxica 0,4102 para LSTM PyTorch e 0,5686 para BERT fine-tuning no limiar 0,50. O BERT melhora identificação nessa condição, mas exige checkpoint de cerca de 416 MiB e mais computação. A LSTM nova de demonstração tem F1 0,5100 no teste, porém foi treinada em outra execução e não substitui o comparativo controlado."),
        p("<b>Arquitetura recomendada para estudo:</b> ingestão com IDs sintéticos → regras e filtros simples → LSTM como triagem econômica opcional → BERT em casos ambíguos ou prioritários → fila humana para os incertos e decisões sensíveis → registro e possibilidade de recurso. O escalonamento deve ser validado com carga real, métricas por grupo e taxa de chegada nos picos."),
        p("O limiar baixo reduz falsos negativos, mas envia cerca de 56,6% dos comentários do teste BERT à fila; extrapolar isso sem dimensionar equipe seria inviável. Nenhuma restrição punitiva automática de texto é justificada pelas metas de precisão atuais. Mais rotulagem, calibração e auditoria são pré-requisitos para produção."),
        p("A LSTM da demonstração foi treinada duas vezes no mesmo ambiente e com seed 42: F1 tóxica de teste 0,5099846 em ambas (diferença 0,0 ponto percentual). O registro está em experimentos/etapa09/reproducao_duas_execucoes.json."),
        h("Autoria, ferramentas e limites"),
        p("Caio coordenou repositório, integração, domínio, fila e relatório; Guilherme trabalhou em dados, fundamentos e CNN; Letícia em LSTM e BERT; Larissa em embeddings, avaliação, interpretação e Model Card, conforme histórico Git. Codex auxiliou organização, revisão, geração/edição de código e documentação; os resultados numéricos citados vêm dos artefatos do projeto. BERTimbau é pré-treinado (NeuralMind, revisão 94d69c9); ToLD-Br e CIFAR-10 são fontes externas indicadas em dados/README.md."),
        p("A defesa oral é individual: os quatro integrantes devem comparecer e conseguir explicar qualquer parte do código. Fonte das exigências: Trabalho_Final_-_Deep_Learning_e_Machine_Learning.pdf, seções 7–9.", True),
    ])
    destino = SAIDA / "relatorio_tecnico.pdf"
    doc = SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=48, rightMargin=48, topMargin=52, bottomMargin=48)
    doc.build(s, onFirstPage=lambda c,d: rodape(c,d,"Relatório técnico"), onLaterPages=lambda c,d: rodape(c,d,"Relatório técnico"))
    return destino


def gerar_experimentos():
    s = []
    pagina(s, "Relatório de experimentos", [
        p("<b>Tema 5 · Protocolo e resultados rastreáveis · 11/12/2026</b>", True),
        p("Este relatório é separado do PDF técnico. As métricas abaixo provêm de experimentos/resultados.csv, JSONs de experimentos/etapa08 e etapa09, e gráficos versionados. Seed 42; texto: 14.682 treino, 3.158 validação, 3.157 teste; imagem: 45.000, 5.000 e 10.000. Nenhum limiar foi escolhido no teste."),
        h("3.1 · Fundamentos"),
        tabela(["Modelo / ativação", "Acurácia val.", "F1 macro", "AUC"], [["Perceptron bots", "0,9233", "0,9166", "0,9650"], ["MLP sigmoide", "0,9289", "0,9225", "0,9674"], ["MLP tanh", "0,9356", "0,9296", "0,9730"], ["MLP ReLU", "0,9356", "0,9296", "0,9742"]], [180, 110, 100, 100]),
        p("XOR: perceptron 50%, MLP 100%. Erro relativo máximo do gradiente numérico: 1,3×10⁻⁹. Fonte: experimentos/resultados.csv e etapa03_gradiente_numerico.csv."),
        figura("etapa03_curvas_ativacoes.png", 430, 245),
    ])
    pagina(s, "3.2 · Imagens e aumento", [
        tabela(["Execução", "Parâmetros", "F1 macro val.", "AUC", "Treino"], [["CNN sem aumento", "224.449", "0,8323", "0,9313", "65,2 s"], ["MLP pixels", "401.665", "0,6691", "0,7907", "40,1 s"], ["CNN com aumento", "224.449", "0,8321", "0,9268", "181,4 s"]], [155, 90, 100, 65, 80]),
        p("GPU T4; TensorFlow 2.18.0; até 20 épocas, early stopping, Adam 0,001, lote 128. O aumento aplica recorte, ruído e JPEG somente ao treino. Nesta execução, não houve ganho de F1 macro. A CNN sem aumento foi selecionada para avaliação final."),
        figura("etapa04_curvas_cnn_mlp.png", 430, 245),
        p("Teste final da CNN: acurácia 0,8614, F1 macro 0,8362, F1 permitida 0,7719, AUC 0,9302; matriz [[6269,731],[655,2345]]. Fonte: etapa04_cnn_mlp.md e etapa08/cnn_metricas_teste.json.", True),
    ])
    pagina(s, "3.3–3.4 · Texto e transferência", [
        tabela(["Modelo", "F1 tóxica val.", "AUC", "Treino", "Latência*"], [["LSTM TF", "0,4030", "0,7088", "40,4 s", "16,959 ms"], ["LSTM PyTorch", "0,4102", "0,7218", "21,8 s", "0,954 ms"], ["BERT aleatório", "0,0000", "0,5057", "405,1 s", "11,174 ms"], ["BERT congelado", "0,3736", "0,7928", "115,2 s", "11,363 ms"], ["BERT fine-tuning", "0,5686", "0,8453", "157,4 s", "11,303 ms"]], [154, 100, 65, 75, 98]),
        p("* GPU T4, modelo carregado e entrada preparada; tokenização não incluída. LSTM: 10 épocas, lote 64, embedding 128, 64 unidades. BERTimbau: 3 épocas, lote 16, máximo 128 tokens, PyTorch 2.5.1, Transformers 4.46.3. Uma semente por estratégia e hiperparâmetros distintos limitam inferência causal."),
        figura("comparativo_f1_toxica.png", 420, 225),
        p("Embeddings: pares sintéticos e similaridade cosseno; registro em experimentos/embeddings/. A função encontra candidatos parecidos, não prova campanha coordenada.", True),
    ])
    pagina(s, "3.5 · Teste, limiares e reprodução", [
        tabela(["Modelo", "N teste", "F1 classe +", "F1 macro", "AUC"], [["BERT fine-tuning", "3.157", "0,5973", "0,7485", "0,8577"], ["CNN", "10.000", "0,7719", "0,8362", "0,9302"], ["LSTM demo nova", "3.157", "0,5100", "0,6913", "0,7731"]], [155, 85, 100, 80, 70]),
        p("BERT: limiar binário 0,375; liberar abaixo de 0,07; 1.787/3.157 casos enviados a humano no teste. LSTM demo treinada após ausência do checkpoint BERT: limiares 0,255 e 0,08; 2.344/3.157 enviados a humano. Ambos mantêm bloqueio textual automático desligado. CNN: 500/5.000 casos de menor confiança da validação vão à fila."),
        p("Reprodução: python main.py preparar-dados --conjuntos toldbr; python -m treino.treinar_demo_etapa09; python -m avaliacao.calibrar_imagem_etapa09; python -m pytest testes -q; python main.py demonstrar --texto 'exemplo sintético' --imagem dados/amostras/imagens/gato_gerado.png. Os checkpoints BERT originais não estão no Git; suas métricas históricas permanecem rastreáveis nos JSONs, mas não foram reproduzidas a partir dos pesos nesta máquina."),
        p("Os gráficos, curvas ROC e matrizes detalhadas estão em experimentos/graficos e etapa08. Valores em proporção; diferenças de até 1 ponto percentual na regeneração devem ser verificadas antes de alegar reprodução integral. CPU e GPU não são diretamente comparáveis.", True),
        p("Repetição efetiva da LSTM demo: duas execuções CPU, seed 42, F1 tóxica de teste 0,5099846 em ambas; diferença 0,0 ponto percentual. Registro: experimentos/etapa09/reproducao_duas_execucoes.json.", True),
    ])
    destino = SAIDA / "relatorio_experimentos.pdf"
    doc = SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=48, rightMargin=48, topMargin=52, bottomMargin=48)
    doc.build(s, onFirstPage=lambda c,d: rodape(c,d,"Experimentos"), onLaterPages=lambda c,d: rodape(c,d,"Experimentos"))
    return destino


if __name__ == "__main__":
    print(gerar_tecnico())
    print(gerar_experimentos())
