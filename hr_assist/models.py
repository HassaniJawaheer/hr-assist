import numpy as np

from hr_assist.chunking import TokenBudget
from hr_assist.config import Settings


def load_embedding_model(settings: Settings):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(settings.cpu_threads)
    model = SentenceTransformer(
        settings.embedding_model, device=settings.embedding_device,
        cache_folder=str(settings.model_cache_dir), trust_remote_code=False,
    )
    model.max_seq_length = min(model.max_seq_length, settings.model_max_tokens)
    return model


def load_budget(settings: Settings, embedding_model) -> TokenBudget:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        settings.reranker_model, cache_dir=str(settings.model_cache_dir), trust_remote_code=False,
    )
    budget = TokenBudget(embedding_model.tokenizer, tokenizer, settings)
    budget.embedding_limit = min(budget.embedding_limit, embedding_model.max_seq_length)
    return budget


def load_reranker(settings: Settings):
    import torch
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        settings.reranker_model, device=settings.reranker_device,
        max_length=settings.model_max_tokens, default_activation_function=torch.nn.Identity(),
        cache_dir=str(settings.model_cache_dir), trust_remote_code=False,
    )


def encode_passages(model, texts: list[str], budget: TokenBudget) -> np.ndarray:
    if any(not budget.fits(text) for text in texts):
        raise ValueError("Un passage dépasse la limite des modèles.")
    inputs = [budget.settings.embedding_passage_prefix + text for text in texts]
    if any(len(budget.embedding.encode(text)) > budget.embedding_limit for text in inputs):
        raise ValueError("Un passage avec son préfixe dépasse la limite du modèle d'embedding.")
    return np.asarray(model.encode(
        inputs, batch_size=16, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False,
    ), dtype=np.float32)
