"""
Local embeddings using sentence-transformers — Phase 4 Batch O.

Why local instead of an API?
- 100% free (no per-call cost)
- No external dependency (works offline)
- Doesn't depend on Core42 / OpenAI supporting embeddings
- After first load, fast: ~50-200 embeddings/sec on CPU

Model: all-MiniLM-L6-v2
- 384 dimensions (smaller than OpenAI's 1536, plenty for similarity)
- ~80MB download on first use (cached afterwards)
- Standard choice for sentence-similarity tasks

The model is lazy-loaded on first use via @lru_cache — startup remains fast.
"""

import logging
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load the model once on first call. Cached for the rest of the process."""
    name = settings.EMBEDDING_MODEL_NAME
    logger.info(f"Loading sentence-transformers model: {name} (one-time)")
    model = SentenceTransformer(name)
    # Older sentence-transformers used `get_sentence_embedding_dimension`;
    # newer versions renamed it. Try the new name first, fall back to old.
    dim_fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    logger.info(f"Model loaded — embedding dim={dim_fn()}")
    return model


def get_embedding(text: str) -> list[float]:
    """Get one embedding vector for a single text string."""
    model = _get_model()
    arr = model.encode(text, show_progress_bar=False)
    return arr.tolist()


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Batch-embed multiple texts. Returns embeddings in input order."""
    if not texts:
        return []
    model = _get_model()
    arr = model.encode(texts, show_progress_bar=False)  # 2D numpy array
    return arr.tolist()  # list of lists


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Cosine similarity between two embedding vectors. Pure Python — no numpy needed.

    Returns a value in [-1.0, 1.0]:
        1.0  = identical meaning
        0.7+ = strong similarity (we use this as 'citation supports claim')
        0.5  = moderate
        0.0  = unrelated
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
