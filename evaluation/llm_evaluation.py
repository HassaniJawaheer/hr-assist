import argparse
import json
from pathlib import Path

from evaluation.dataset import Dataset, EvaluationQuestion, load_dataset
from evaluation.runtime import build_retriever
from hr_assist.config import Settings
from hr_assist.generation import Generator
from hr_assist.retrieval import Retriever
from hr_assist.schemas import AskResponse, ServiceError
from hr_assist.service import resolve_sources


def evaluate_question(
    question: EvaluationQuestion, retriever: Retriever, generator: Generator,
) -> dict[str, object]:
    result: dict[str, object] = {
        **question.model_dump(mode="json"),
        "passages": [],
        "generation_attempted": False,
        "response": None,
        "evidence_ids": [],
        "error": None,
    }
    try:
        retrieval = retriever.search(question.question)
        evidence = {}
        passages = []
        for number, hit in enumerate(retrieval.selected, start=1):
            identifier = f"EVIDENCE_{number:02d}"
            chunk = retriever.chunks[hit.chunk_id]
            evidence[identifier] = chunk
            passages.append({
                "evidence_id": identifier,
                **chunk.model_dump(mode="json"),
                "reranker_score": hit.score,
            })
        result["passages"] = passages
        if evidence:
            result["generation_attempted"] = True
            generated = generator.generate(question.question, evidence)
            result["evidence_ids"] = generated.evidence_ids
            response = AskResponse(
                status=generated.status, answer=generated.answer,
                sources=resolve_sources(generated, evidence),
            )
        else:
            response = AskResponse(
                status="insufficient_information",
                answer="Aucun passage suffisamment pertinent n'a été retrouvé pour répondre à cette question.",
                sources=[],
            )
        result["response"] = response.model_dump(mode="json")
    except (ServiceError, ValueError, RuntimeError) as exc:
        error: dict[str, object] = {"type": type(exc).__name__, "message": str(exc)}
        if isinstance(exc, ServiceError):
            error["status_code"] = exc.status_code
        result["error"] = error
    return result


def collect_answers(
    dataset: Dataset, retriever: Retriever, generator: Generator, output: Path,
) -> int:
    results = []
    errors = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write("[]\n")
        stream.flush()
        for number, question in enumerate(dataset.questions, start=1):
            result = evaluate_question(question, retriever, generator)
            results.append(result)
            errors += int(result["error"] is not None)
            stream.seek(0)
            json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.truncate()
            stream.flush()
            print(f"{number}/{len(dataset.questions)} — {question.question_id}", flush=True)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Collecter les réponses du LLM pour une revue humaine.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/evaluation.json"))
    parser.add_argument("--output", type=Path, default=Path("result/llm-evaluation-01.json"))
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Le fichier de sortie existe déjà ; choisir un nouveau chemin.")
        dataset = load_dataset(args.dataset)
        settings = Settings()
        retriever = build_retriever(settings)
        generator = Generator(settings)
        try:
            errors = collect_answers(dataset, retriever, generator, args.output)
        finally:
            generator.close()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Collecte interrompue : {exc}")
        return 1
    print(f"Réponses : {args.output} ; {len(dataset.questions)} questions, {errors} erreurs.")
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
