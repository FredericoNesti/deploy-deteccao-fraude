import argparse
import logging
from pathlib import Path

from fraud_detection.config import MODEL_NAMES, PROJECT_ROOT, TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detecção de fraude em cartões de crédito")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Baixar creditcard.csv do Kaggle")
    download.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    download.add_argument("--force", action="store_true", help="Baixar novamente")

    eda = commands.add_parser("eda", help="Exportar análise exploratória")
    eda.add_argument("--data-path", type=Path, default=TrainingConfig.data_path)
    eda.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "eda")

    train = commands.add_parser("train", help="Treinar, comparar e salvar o melhor modelo")
    train.add_argument("--config", type=Path, help="YAML para gerar um bundle versionado local")
    train.add_argument("--data-path", type=Path, default=TrainingConfig.data_path)
    train.add_argument("--output-dir", type=Path, default=None)
    train.add_argument(
        "--models", nargs="+", choices=(*MODEL_NAMES, "all"), default=list(TrainingConfig.models)
    )
    train.add_argument("--n-estimators", type=int, default=100)
    train.add_argument("--max-rounds", type=int, default=1000)
    train.add_argument("--early-stopping", type=int, default=50)
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--n-jobs", type=int, default=4)
    train.add_argument("--random-state", type=int, default=2018)
    train.add_argument("--threshold", type=float, default=0.5)

    predict = commands.add_parser("predict", help="Gerar predições para um CSV de transações")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument(
        "--model-path", type=Path, default=PROJECT_ROOT / "artifacts" / "model.joblib"
    )
    predict.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports" / "predictions.csv"
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.command == "download":
            from fraud_detection.data import KaggleDownloader

            print(KaggleDownloader().download(args.data_dir, force=args.force))
        elif args.command == "eda":
            from fraud_detection.data import CreditCardDataset
            from fraud_detection.eda import ExploratoryAnalysis

            ExploratoryAnalysis().run(CreditCardDataset().load(args.data_path), args.output_dir)
            print(f"Análise salva em {args.output_dir}")
        elif args.command == "train" and args.config is not None:
            import yaml

            from fraud_detection.api.schemas import ModelConfiguration, TrainRequest
            from fraud_detection.api.service import FraudService, ServiceError, Settings

            config_path = args.config.resolve()
            data_path = args.data_path.resolve()
            try:
                config = ModelConfiguration.model_validate(yaml.safe_load(config_path.read_text()))
            except yaml.YAMLError as exc:
                raise ValueError(f"Configuração YAML inválida: {config_path}") from exc
            settings = Settings(
                config_dir=config_path.parent,
                data_dir=data_path.parent,
                output_dir=args.output_dir or PROJECT_ROOT / "artifacts" / "training",
                manifest_path=config_path.parent / "serving.yaml",
            )
            request = TrainRequest(
                model_type=config.model_type,
                configuration_artifact=config_path.name,
                dataset=data_path.name,
                threshold=config.threshold,
            )
            try:
                report = FraudService(settings).train(request)
            except ServiceError as exc:
                raise ValueError(exc.message) from exc
            print(f"Modelo: {report['model_type']}")
            print(f"Versão: {report['model_version']}")
            print(f"Artefatos salvos em {report['artifact_directory']}")
            for name in report["files"]:
                if name.endswith(".joblib"):
                    print(f"Arquivo: {name}")
        elif args.command == "train":
            from fraud_detection.pipeline import FraudTrainingPipeline

            options = vars(args).copy()
            options.pop("command")
            options.pop("config")
            options["output_dir"] = args.output_dir or TrainingConfig.output_dir
            options["models"] = tuple(MODEL_NAMES if "all" in args.models else args.models)
            report = FraudTrainingPipeline(TrainingConfig(**options)).run()
            print(f"Melhor modelo: {report['best_model']}")
            print(f"Average Precision no teste: {report['test']['average_precision']:.6f}")
            print(f"Artefatos salvos em {options['output_dir']}")
        elif args.command == "predict":
            import pandas as pd

            from fraud_detection.pipeline import FraudPredictor

            predictions = FraudPredictor(args.model_path).predict(pd.read_csv(args.input))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(args.output, index=False)
            print(f"Predições salvas em {args.output}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Erro: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
