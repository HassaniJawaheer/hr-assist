import hashlib
import json
import platform
import random
from importlib.metadata import version

import numpy as np
from pydantic import JsonValue

from hr_assist.config import Settings
from hr_assist.indexing import LocalIndex, load_index
from hr_assist.models import load_budget, load_embedding_model, load_reranker
from hr_assist.retrieval import Retriever


SEED = 0


def build_retriever(settings: Settings) -> Retriever:
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    index = load_index(settings)
    embedding_model = load_embedding_model(settings)
    budget = load_budget(settings, embedding_model)
    reranker = load_reranker(settings)
    return Retriever(settings, index, embedding_model, reranker, budget)


def runtime_metadata(settings: Settings, index: LocalIndex, retriever: Retriever) -> dict[str, JsonValue]:
    configuration = settings.index_configuration()
    for name in ("retrieval_top_n", "rrf_constant", "rerank_top_k", "rerank_threshold", "cpu_threads",
                 "embedding_device", "reranker_device"):
        configuration[name] = getattr(settings, name)
    manifest = json.dumps(index.manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    embedding_config = retriever.embedding_model[0].auto_model.config
    reranker_config = retriever.reranker.model.config
    return {
        "seed": SEED,
        "deterministic_algorithms": True,
        "configuration": configuration,
        "index_manifest": index.manifest,
        "index_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "model_revisions": {
            "embedding": getattr(embedding_config, "_commit_hash", None),
            "reranker": getattr(reranker_config, "_commit_hash", None),
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {name: version(name) for name in (
            "torch", "numpy", "sentence-transformers", "transformers", "rank-bm25", "pydantic")},
    }
