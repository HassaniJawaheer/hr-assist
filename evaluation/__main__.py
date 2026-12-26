import argparse
import logging
from pathlib import Path
from typing import Sequence, cast

from hr_assist.config import Settings

from evaluation.dataset import load_dataset, validate_separation
from evaluation.report import Split, write_report
from evaluation.runner import evaluate_dataset
from evaluation.runtime import build_retriever, runtime_metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Évaluer uniquement le retrieval de HR Assist.")
    parser.add_argument("--calibration-dataset", type=Path, required=True)
    parser.add_argument("--evaluation-dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("calibration", "evaluation"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("Le fichier de sortie existe déjà ; choisir un nouveau chemin.")
        calibration = load_dataset(args.calibration_dataset)
        evaluation = load_dataset(args.evaluation_dataset)
        validate_separation(calibration, evaluation)
        split = cast(Split, args.split)
        dataset = calibration if split == "calibration" else evaluation
        settings = Settings()
        retriever = build_retriever(settings)
        metadata = runtime_metadata(settings, retriever.index, retriever)
        metadata["calibration_dataset_sha256"] = calibration.fingerprint
        metadata["evaluation_dataset_sha256"] = evaluation.fingerprint
        report = evaluate_dataset(dataset, split, retriever, retriever.index, settings, metadata)
        write_report(report, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        logging.error("Évaluation interrompue : %s", exc)
        return 1
    counts = report.aggregate
    print(f"Résultats : {args.output} ; {counts.valid_answerable + counts.valid_unanswerable} questions valides, "
          f"{counts.invalid_annotations} annotations invalides, {counts.retrieval_errors} erreurs de retrieval.")
    return 2 if counts.invalid_annotations or counts.retrieval_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
