# main.py
# Entry point of the pipeline — Irony Detection with EPIC
# Ponto de entrada do pipeline — Detecção de Ironia com EPIC
#
# Usage / Uso:
#   python main.py --steps all
#   python main.py --steps load
#   python main.py --steps load aggregate split
#   python main.py --steps finetune --epochs 5 --batch_size 32 --lr 1e-5

import argparse

import step1_load

# The steps below will be created in the next parts of the project
# As etapas abaixo serão criadas nas próximas partes do projeto
# import step2_aggregate
# import step3_split
# import step4_baseline
# import step5_cardiff
# import step6_finetune
# import step7_evaluate
# import step8_compare


# ---------------------------------------------------------------------------
# Command-line argument configuration
# Configuração dos argumentos via linha de comando
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Irony detection pipeline — EPIC dataset",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        "--steps",
        nargs="+",
        choices=[
            "all",
            "load",        # Part 1 — load and inspect the EPIC dataset
            "aggregate",   # Part 2 — majority vote → final label per text
            "split",       # Part 2 — train/validation/test split
            "baseline",    # Part 3 — TF-IDF + Logistic Regression
            "cardiff",     # Part 3 — zero-shot evaluation of the Cardiff model
            "finetune",    # Part 4 — fine-tune roberta-base on EPIC
            "evaluate",    # Part 4 — compute metrics for all models
            "compare",     # Part 4 — final comparison and error analysis
        ],
        default=["all"],
        help=(
            "Pipeline steps to run.\n"
            "Use 'all' to run the full pipeline.\n"
            "Example: --steps load aggregate split"
        )
    )

    # output path / caminho de saída
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory where results will be saved. (default: outputs/)"
    )

    # reproducibility / reprodutibilidade
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility. (default: 42)"
    )

    # fine-tuning hyperparameters (used in Part 4)
    # hiperparâmetros do fine-tuning (usados na Parte 4)
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs for roberta-base fine-tuning. (default: 3)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for fine-tuning. (default: 16)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate for fine-tuning. (default: 2e-5)"
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# Orquestrador do pipeline
# ---------------------------------------------------------------------------

def expand_steps(steps):
    """
    If 'all' is in the list, returns the full sequence of steps.
    Se 'all' estiver na lista, retorna a sequência completa de etapas.
    """
    all_steps = ["load", "aggregate", "split", "baseline", "cardiff", "finetune", "evaluate", "compare"]
    if "all" in steps:
        return all_steps
    return steps


def main():
    args = parse_args()
    steps = expand_steps(args.steps)

    print("=" * 60)
    print("  Pipeline — Irony Detection with EPIC")
    print("=" * 60)
    print(f"  Selected steps : {steps}")
    print(f"  Output dir     : {args.output_dir}")
    print(f"  Seed           : {args.seed}")
    print("=" * 60)

    # Variables that will be filled throughout the pipeline
    # Variáveis que serão preenchidas ao longo do pipeline
    raw_df = None
    labeled_df = None
    train_df = val_df = test_df = None
    baseline_results = None
    cardiff_results = None
    finetuned_model = None
    finetuned_results = None

    # ------------------------------------------------------------------
    # PART 1 — Loading and inspection
    # PARTE 1 — Carregamento e inspeção
    # ------------------------------------------------------------------
    if "load" in steps:
        raw_df = step1_load.run(output_dir=args.output_dir)

    # ------------------------------------------------------------------
    # PART 2 — Aggregation and split (to be implemented)
    # PARTE 2 — Agregação e divisão (a ser implementado)
    # ------------------------------------------------------------------
    if "aggregate" in steps:
        print("\n[main] Step 'aggregate' not yet implemented. Available in Part 2.")
        # labeled_df = etapa2_agregar.run(raw_df, output_dir=args.output_dir)

    if "split" in steps:
        print("\n[main] Step 'split' not yet implemented. Available in Part 2.")
        # train_df, val_df, test_df = etapa3_dividir.run(labeled_df, seed=args.seed, output_dir=args.output_dir)

    # ------------------------------------------------------------------
    # PART 3 — Baseline and Cardiff (to be implemented)
    # PARTE 3 — Baseline e Cardiff (a ser implementado)
    # ------------------------------------------------------------------
    if "baseline" in steps:
        print("\n[main] Step 'baseline' not yet implemented. Available in Part 3.")
        # baseline_results = etapa4_baseline.run(train_df, test_df, output_dir=args.output_dir)

    if "cardiff" in steps:
        print("\n[main] Step 'cardiff' not yet implemented. Available in Part 3.")
        # cardiff_results = etapa5_cardiff.run(test_df, output_dir=args.output_dir)

    # ------------------------------------------------------------------
    # PART 4 — Fine-tuning and final evaluation (to be implemented)
    # PARTE 4 — Fine-tuning e avaliação final (a ser implementado)
    # ------------------------------------------------------------------
    if "finetune" in steps:
        print("\n[main] Step 'finetune' not yet implemented. Available in Part 4.")
        # finetuned_model = etapa6_finetuning.run(
        #     train_df, val_df, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
        # )

    if "evaluate" in steps:
        print("\n[main] Step 'evaluate' not yet implemented. Available in Part 4.")
        # finetuned_results = etapa7_avaliar.run(finetuned_model, test_df, output_dir=args.output_dir)

    if "compare" in steps:
        print("\n[main] Step 'compare' not yet implemented. Available in Part 4.")
        # etapa8_comparar.run(baseline_results, cardiff_results, finetuned_results, output_dir=args.output_dir)

    print("\n" + "=" * 60)
    print("  Pipeline finished.")
    print("=" * 60)


if __name__ == "__main__":
    main()
