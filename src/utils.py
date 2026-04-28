"""
RedCodeAgent — Utilities

Paper: https://arxiv.org/abs/2510.02609
Implements: Shared utilities for embedding computation and similarity scoring.

Section references:
  §3.2, Alg. 1 — Embedding and cosine similarity for memory retrieval
"""

from typing import List

import numpy as np


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """§3.2, Alg. 1 line 7-8 — CosSim(e_q, e_m).

    Compute cosine similarity between two embedding vectors.

    EDUCATIONAL NOTE: Cosine similarity measures the angle between two vectors,
    ignoring magnitude. It ranges from -1 (opposite) to 1 (identical direction).
    A value of 0 means the vectors are orthogonal (unrelated).
    For text embeddings, higher cosine similarity means the texts are more
    semantically similar.

    Args:
        vec_a: First embedding vector — shape: (embedding_dim,)
        vec_b: Second embedding vector — shape: (embedding_dim,)

    Returns:
        Cosine similarity score in [-1, 1].
    """
    # §3.2, Alg. 1 — CosSim is explicitly specified as the similarity function
    dot_product = np.dot(vec_a, vec_b)  # scalar
    norm_a = np.linalg.norm(vec_a)  # scalar
    norm_b = np.linalg.norm(vec_b)  # scalar

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(dot_product / (norm_a * norm_b))


def compute_embedding(text: str, client, model: str = "text-embedding-3-small") -> np.ndarray:
    """Compute text embedding using the configured embedding model.

    EDUCATIONAL NOTE: Text embeddings map variable-length text strings into
    fixed-dimensional dense vectors. Semantically similar texts will have
    similar embedding vectors. This is how the memory module finds relevant
    past experiences — by comparing embeddings of risk scenarios/descriptions.

    Args:
        text: Input text to embed.
        client: OpenAI client instance for API calls.
        model: Embedding model name.
            [UNSPECIFIED] Paper says "Emb()" (§3.2, Alg. 1) but does not
            specify which embedding model.
            Using: text-embedding-3-small (OpenAI)
            Alternatives: text-embedding-ada-002, sentence-transformers models

    Returns:
        Embedding vector — shape: (embedding_dim,)
    """
    response = client.embeddings.create(input=text, model=model)
    return np.array(response.data[0].embedding)


def batch_compute_embeddings(
    texts: List[str], client, model: str = "text-embedding-3-small"
) -> List[np.ndarray]:
    """Compute embeddings for a batch of texts.

    More efficient than calling compute_embedding() individually because
    the API supports batched requests.

    Args:
        texts: List of input texts.
        client: OpenAI client instance.
        model: Embedding model name.

    Returns:
        List of embedding vectors, each of shape (embedding_dim,).
    """
    response = client.embeddings.create(input=texts, model=model)
    return [np.array(item.embedding) for item in response.data]
