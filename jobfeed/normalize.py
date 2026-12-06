"""Normalization utilities for job feed."""

from __future__ import annotations

import re


def clean_html(text: str) -> str:
    """Strip HTML tags from text and collapse whitespace.

    Args:
        text: Text possibly containing HTML tags.

    Returns:
        Plain text with HTML tags removed and whitespace normalized.
    """
    if not text:
        return ""
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Common English stopwords for language detection
_ENGLISH_STOPWORDS = {
    "the", "and", "to", "of", "a", "in", "is", "it", "you", "that",
    "he", "was", "for", "on", "are", "as", "with", "his", "they", "at",
    "be", "this", "have", "from", "or", "one", "had", "by", "word", "but",
    "not", "what", "all", "were", "we", "when", "your", "can", "said",
    "there", "use", "an", "each", "which", "she", "do", "how", "their",
    "if", "will", "up", "other", "about", "out", "many", "then", "them",
    "these", "so", "some", "her", "would", "make", "like", "into", "him",
    "time", "has", "look", "two", "more", "write", "go", "see", "number",
    "no", "way", "could", "people", "my", "than", "first", "water", "been",
    "call", "who", "oil", "its", "now", "find", "long", "down", "day",
    "did", "get", "come", "made", "may", "part", "over", "under", "again",
    "further", "then", "once", "here", "there", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "only", "own", "same", "than", "too", "very", "just", "don",
    "should", "now", "ll", "re", "ve", "aren", "couldn", "didn", "doesn",
    "hadn", "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn",
    "shan", "shouldn", "wasn", "weren", "won", "wouldn"
}


def is_english(text: str) -> bool:
    """Check if text appears to be English.

    Uses two heuristics:
    1. ASCII character ratio > 0.85
    2. Contains at least 2 common English stopwords

    Args:
        text: Text to check.

    Returns:
        True if text appears to be English, False otherwise.
    """
    if not text:
        return False

    # Check ASCII ratio
    ascii_count = sum(1 for c in text if ord(c) < 128)
    ascii_ratio = ascii_count / len(text) if text else 0

    if ascii_ratio <= 0.85:
        return False

    # Check for English stopwords
    words = set(re.findall(r"\b[a-z]+\b", text.lower()))
    stopword_count = len(words & _ENGLISH_STOPWORDS)

    return stopword_count >= 2