import argparse
import hashlib
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from evaluation.report import read_report, write_payload
from evaluation.thresholds import calibrate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comparer les seuils sur un rapport de calibration existant.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, nargs="+", default=[3])
    parser.add_argument("--thresholds", type=float, nargs="+", default=None)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("Le fichier de sortie existe déjà ; choisir un nouveau chemin.")
        report = read_report(args.report)
        source_hash = hashlib.sha256(args.report.read_bytes()).hexdigest()
        result = calibrate(report, args.top_k, args.thresholds, source_hash)
        write_payload(asdict(result), args.output)
    except (OSError, ValueError) as exc:
        logging.error("Calibration interrompue : %s", exc)
        return 1
    print(f"Comparaison de {len(result.trials)} réglages enregistrée dans {args.output}.")
    if result.recommendation is None:
        print("Pas de recommandation : il faut des questions valides répondables et non répondables.")
    else:
        best = result.recommendation
        print(f"Proposition selon le critère documenté : RERANK_THRESHOLD={best.threshold!r}, "
              f"RERANK_TOP_K={best.top_k}. La configuration de l’application reste inchangée.")
    return 2 if any(question.status != "ok" for question in report.questions) else 0


if __name__ == "__main__":
    raise SystemExit(main())
