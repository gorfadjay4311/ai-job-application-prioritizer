"""Sentence Transformer embedding engine for the AI Job Application Prioritization System.

Uses all-MiniLM-L6-v2 to encode resume and job description text into 384-dimensional
vectors for semantic similarity comparison.

IMPORTANT: This module loads the model once and reuses it. Do NOT reload for every comparison.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


# Load model once at module level - reusable across comparisons
# all-MiniLM-L6-v2 produces 384-dimensional embeddings
_model: SentenceTransformer | None = None

# Maximum word-pieces (tokens) the model can handle
MAX_WORDPIECES = 256


def _get_model() -> SentenceTransformer:
    """Lazy-load the SentenceTransformer model, caching it for reuse.

    Returns:
        The loaded model instance.
    """
    global _model
    if _model is None:
        print("Loading SBERT model 'all-MiniLM-L6-v2' (first time)...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print(f"Model loaded. Embedding dimension: {_model.get_sentence_embedding_dimension()}")
    return _model


def embed_text(text: str) -> List[float]:
    """Encode a single text string into an embedding vector.

    Args:
        text: Input text to encode.

    Returns:
        Embedding vector as a list of floats (length 384 for all-MiniLM-L6-v2).

    Raises:
        ValueError: If text is empty or None.
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty or whitespace-only")

    model = _get_model()
    # encode returns a 2D numpy array; squeeze to 1D then convert to list
    embedding = model.encode([text])[0]
    return embedding.tolist()


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Encode multiple text strings into embedding vectors.

    Args:
        texts: List of input texts to encode.

    Returns:
        List of embedding vectors, each as a list of floats (length 384).

    Raises:
        ValueError: If any text in the list is empty or None.
    """
    if not texts:
        return []

    # Validate all texts first
    for i, text in enumerate(texts):
        if not text or not text.strip():
            raise ValueError(f"Text at index {i} cannot be empty or whitespace-only")

    model = _get_model()
    embeddings = model.encode(texts)
    return embeddings.tolist()


def get_sentence_embedding_dimension() -> int:
    """Return the embedding vector dimensionality for the loaded model.

    Returns:
        Integer embedding dimension (384 for all-MiniLM-L6-v2).
    """
    model = _get_model()
    return model.get_sentence_embedding_dimension()


def count_wordpieces(text: str) -> int:
    """Count the number of word-pieces (tokens) in the given text.

    Args:
        text: Input text to tokenize.

    Returns:
        Number of word-pieces (tokens) in the text.
    """
    return len(_get_model().tokenizer(text, add_special_tokens=False)["input_ids"])


def embed_long_text(
    text: str, window_words: int = 128, stride_words: int = 64
) -> List[float]:
    """Encode long text by splitting into overlapping windows and averaging embeddings.

    This handles text that exceeds the model's 256 word-piece limit by chunking
    into overlapping word windows, embedding each window, and averaging the results.

    Args:
        text: Input text to encode (can be longer than 256 word-pieces).
        window_words: Number of words per window (default: 128).
        stride_words: Number of words to advance between windows (default: 64).

    Returns:
        Normalized embedding vector as a list of floats (length 384).

    Raises:
        ValueError: If text is empty or whitespace-only.
    """
    # 1. Raise the same ValueError as embed_text for empty/whitespace text
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty or whitespace-only")

    # 2. words = text.split(). If len(words) <= window_words: return embed_text(text).
    words = text.split()
    if len(words) <= window_words:
        return embed_text(text)

    # 3. Build windows: start = 0; loop: append words[start:start+window_words];
    #    if start + window_words >= len(words): break; start += stride_words.
    windows = []
    start = 0
    while True:
        window = words[start : start + window_words]
        windows.append(window)
        if start + window_words >= len(words):
            break
        start += stride_words

    # 4. vecs = np.array(embed_texts([" ".join(w) for w in windows]))  # one batch call
    window_texts = [" ".join(w) for w in windows]
    vecs = np.array(embed_texts(window_texts))

    # 5. mean = vecs.mean(axis=0); return (mean / np.linalg.norm(mean)).tolist()
    mean = vecs.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm == 0:
        return [0.0] * get_sentence_embedding_dimension()
    return (mean / norm).tolist()