
# Reprodução das etapas 05 e 06

## Ambiente experimental

- Python 3.12.12.
- TensorFlow 2.18.0.
- Keras 3.7.0.
- PyTorch 2.5.1+cu124.
- TorchVision 0.20.1+cu124.
- Transformers 4.46.3.
- NumPy 1.26.4.
- Pandas 2.2.3.
- Scikit-learn 1.5.2.
- GPU NVIDIA Tesla T4.
- Semente 42.

## Preparação

Executar na raiz do repositório:

    python -m pip install -r requirements.txt

    python main.py preparar-dados --conjuntos toldbr

## Compatibilidade no Google Colab

Durante os experimentos, foram identificadas
incompatibilidades entre bibliotecas pré-instaladas
no ambiente do Colab.

Foi necessário remover JAX e JAXLIB:

    python -m pip uninstall -y jax jaxlib

Foi necessário instalar a versão do TorchVision
compatível com PyTorch 2.5.1:

    python -m pip install --no-deps --force-reinstall torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124

Para TensorFlow, foi instalado cuDNN 9.3 em um
diretório isolado:

    python -m pip install --no-deps --target /content/tf_cudnn93 nvidia-cudnn-cu12==9.3.0.75

Esses ajustes foram específicos do ambiente Colab.
Não são necessariamente exigidos em outros ambientes.

## Treinamento das LSTMs

TensorFlow no ambiente Colab utilizado:

    LD_LIBRARY_PATH=/content/tf_cudnn93/nvidia/cudnn/lib:$LD_LIBRARY_PATH python main.py treinar --modelo lstm-tf --epocas 10

PyTorch:

    python main.py treinar --modelo lstm-torch --epocas 10

## Treinamento do BERT

Inicialização aleatória:

    python main.py treinar --modelo bert --estrategia aleatorio --epocas 3

Encoder congelado:

    python main.py treinar --modelo bert --estrategia congelado --epocas 3

Fine-tuning parcial:

    python main.py treinar --modelo bert --estrategia fine_tuning --epocas 3

## Avaliação

Os comandos textuais utilizam a partição de validação.

    python main.py avaliar --modelo lstm-torch

    python main.py avaliar --modelo bert --estrategia fine_tuning

Avaliação com limiar selecionado:

    python main.py avaliar --modelo bert --estrategia fine_tuning --limiar 0.35

## Demonstração

    python main.py demonstrar --texto "Desejo um excelente dia para você!"

    python main.py demonstrar --texto "Você é um idiota e ninguém gosta de você."

O modelo padrão da demonstração textual é o
BERTimbau com fine-tuning parcial e limiar de 0,35.

## Testes automatizados

    python -m pytest testes/test_lstm.py testes/test_bert.py -v

Os testes do BERT necessitam dos arquivos públicos
do modelo disponíveis localmente ou acesso à internet.

## Armazenamento

Os checkpoints e o vocabulário ajustado das LSTMs
não são publicados diretamente no GitHub.

Podem ser regenerados pelos comandos de treinamento.

Os resultados agregados, códigos, testes e gráficos
são versionados no repositório.

Os dados brutos e processados não são versionados.
