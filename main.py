"""Entrada de linha de comando; a lógica dos modelos fica nos módulos."""

import argparse
from collections.abc import Sequence


MODELOS = ("bots", "cnn", "lstm-tf", "lstm-torch", "bert")


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Moderação de conteúdo em rede social fictícia"
    )
    comandos = parser.add_subparsers(dest="comando")
    preparar = comandos.add_parser("preparar-dados", help="Preparar as divisões dos dados")
    preparar.add_argument(
        "--conjuntos", nargs="+", choices=("toldbr", "cifar10", "bots"),
        default=["toldbr", "cifar10", "bots"],
    )

    treinar = comandos.add_parser("treinar", help="Treinar um modelo")
    treinar.add_argument("--modelo", choices=MODELOS, required=True)
    treinar.add_argument("--epocas", type=int, help="máximo de épocas (CNN: padrão 20)")

    avaliar = comandos.add_parser("avaliar", help="Avaliar um modelo")
    avaliar.add_argument("--modelo", choices=MODELOS, required=True)

    demonstrar = comandos.add_parser("demonstrar", help="Inferir imagem e texto novos")
    demonstrar.add_argument("--texto")
    demonstrar.add_argument("--imagem")

    fila = comandos.add_parser("fila", help="Consultar a fila de revisão humana")
    fila.add_argument("acao", choices=("listar", "decidir"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = criar_parser()
    args = parser.parse_args(argv)
    if args.comando is None:
        parser.print_help()
        return 0
    if args.comando == "preparar-dados":
        from dados.preparar import preparar_dados

        preparar_dados(args.conjuntos)
        return 0
    if args.comando == "treinar" and args.modelo == "bots":
        from treino.experimento_fundamentos import executar_tudo

        executar_tudo()
        return 0
    if args.comando == "treinar" and args.modelo == "cnn":
        from treino.treinar_cnn import EPOCAS, executar_tudo as treinar_cnn

        treinar_cnn(epocas=args.epocas or EPOCAS)
        return 0
    parser.error(
        f"'{args.comando}' está definido no contrato, mas ainda não foi implementado. "
        "Consulte a etapa correspondente no README."
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
