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
    treinar.add_argument(
        "--estrategia",
        choices=("aleatorio", "congelado", "fine_tuning"),
        default="fine_tuning",
        help="Estratégia de treinamento do BERTimbau."
    )

    avaliar = comandos.add_parser("avaliar", help="Avaliar um modelo")
    avaliar.add_argument("--modelo", choices=MODELOS, required=True)

    avaliar.add_argument(
        "--estrategia",
        choices=("aleatorio", "congelado", "fine_tuning"),
        default="fine_tuning"
    )

    avaliar.add_argument(
        "--limiar",
        type=float,
        default=0.5
    )


    demonstrar = comandos.add_parser("demonstrar", help="Inferir imagem e texto novos")
    demonstrar.add_argument("--texto")
    demonstrar.add_argument("--imagem")

    demonstrar.add_argument(
        "--modelo",
        choices=("lstm-tf", "lstm-torch", "bert"),
        default="bert"
    )

    demonstrar.add_argument(
        "--estrategia",
        choices=("aleatorio", "congelado", "fine_tuning"),
        default="fine_tuning"
    )

    demonstrar.add_argument(
        "--limiar",
        type=float,
        default=None
    )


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

    if args.comando == "treinar" and args.modelo == "lstm-tf":
        from treino.treinar_lstm import EPOCAS, treinar_tensorflow

        treinar_tensorflow(epocas=args.epocas or EPOCAS)
        return 0
    if args.comando == "treinar" and args.modelo == "lstm-torch":
        from treino.treinar_lstm import EPOCAS, treinar_pytorch

        treinar_pytorch(epocas=args.epocas or EPOCAS)
        return 0


    if args.comando == "treinar" and args.modelo == "bert":
        from treino.treinar_bert import EPOCAS, treinar_bert

        treinar_bert(
            estrategia=args.estrategia,
            epocas=args.epocas or EPOCAS
        )

        return 0


    if args.comando in ("avaliar", "demonstrar"):
        if args.limiar is not None and not 0 <= args.limiar <= 1:
            parser.error("O limiar deve estar entre 0 e 1.")

    if args.comando == "avaliar" and args.modelo in (
        "lstm-tf", "lstm-torch", "bert"
    ):
        from avaliacao.operacoes_textuais import avaliar_textual

        avaliar_textual(
            modelo=args.modelo,
            estrategia=args.estrategia,
            limiar=args.limiar
        )

        return 0

    if (
        args.comando == "demonstrar"
        and args.texto is not None
        and args.imagem is None
    ):
        from avaliacao.operacoes_textuais import demonstrar_textual

        limiar = args.limiar

        if limiar is None:
            limiar = (
                0.35
                if args.modelo == "bert"
                and args.estrategia == "fine_tuning"
                else 0.5
            )

        demonstrar_textual(
            texto=args.texto,
            modelo=args.modelo,
            estrategia=args.estrategia,
            limiar=limiar
        )

        return 0

    parser.error(
        f"'{args.comando}' está definido no contrato, mas ainda não foi implementado. "
        "Consulte a etapa correspondente no README."
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
