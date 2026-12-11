"""Acrescenta avaliações finais e a execução da demo ao CSV experimental."""

import csv
import json
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "experimentos" / "resultados.csv"


def ler(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def linha(execucao, etapa, item, modelo, particao, n, dispositivo, versoes, metricas, obs, tempo="", latencia=""):
    return {
        "execucao": execucao, "etapa": etapa, "item": item, "modelo": modelo,
        "seed": 42, "particao": particao, "n_amostras": n,
        "dispositivo": dispositivo, "versoes": versoes,
        "tempo_treino_s": tempo, "latencia_ms": latencia,
        "acuracia": metricas.get("acuracia", ""),
        "precisao": metricas.get("precisao", ""),
        "recall": metricas.get("recall", ""),
        "f1_macro": metricas.get("f1_macro", ""),
        "f1_toxica": metricas.get("f1_toxica", ""),
        "auc": metricas.get("auc", ""), "observacoes": obs,
    }


def executar():
    with CSV.open(newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        campos = leitor.fieldnames
        linhas = list(leitor)
    novos = []
    e8 = RAIZ / "experimentos" / "etapa08"
    bert = ler(e8 / "bert_metricas_teste.json")
    m = bert["classificacao_binaria"]
    c1 = m["por_classe"]["1"]
    novos.append(linha("e08_bert_teste", "08", "3.5", "bert_fine_tuning", "teste", 3157, "cuda", "torch=2.5.1;transformers=4.46.3", {
        "acuracia": m["acuracia"], "precisao": c1["precisao"], "recall": c1["recall"], "f1_macro": m["f1_macro"], "f1_toxica": c1["f1"], "auc": m["auc"]
    }, "limiar=0.375; checkpoint SHA registrado em etapa08/bert_metricas_teste.json"))
    cnn = ler(e8 / "cnn_metricas_teste.json")
    c1 = cnn["por_classe"]["1"]
    novos.append(linha("e08_cnn_teste", "08", "3.5", "cnn_tf", "teste", 10000, "cpu", "tensorflow=2.18.0", {
        "acuracia": cnn["acuracia"], "precisao": c1["precisao"], "recall": c1["recall"], "f1_macro": cnn["f1_macro"], "auc": cnn["auc"]
    }, f"classe positiva=permitida; F1 permitida={c1['f1']:.6f}; limiar=0.5"))
    e9 = ler(RAIZ / "experimentos" / "etapa09" / "lstm_tf_demo_resultado.json")
    for particao in ("validacao", "teste"):
        m = e9[f"metricas_{particao}"]
        novos.append(linha(f"e09_lstm_tf_demo_{particao}", "09", "3.5", "lstm_tf_demo", particao, e9[f"n_{particao}"], e9["dispositivo"], "tensorflow=2.18.0;numpy=1.26.4", m, "nova execucao; early stopping; limiar F1=0.255; checkpoint SHA em etapa09", e9["tempo_treino_s"] if particao == "validacao" else ""))
    ids = {l["execucao"] for l in novos}
    linhas = [l for l in linhas if l["execucao"] not in ids] + novos
    with CSV.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(linhas)
    return len(novos)


if __name__ == "__main__":
    print(f"{executar()} avaliações consolidadas em {CSV}")
