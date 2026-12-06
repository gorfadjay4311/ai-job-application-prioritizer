"""Tests for normalization utilities."""

from __future__ import annotations

import pytest

from jobfeed.normalize import clean_html, is_english


class TestCleanHtml:
    """Tests for clean_html function."""

    def test_strips_basic_tags(self) -> None:
        assert clean_html("<p>Hello World</p>") == "Hello World"

    def test_strips_nested_tags(self) -> None:
        assert clean_html("<div><span>Nested</span></div>") == "Nested"

    def test_collapses_whitespace(self) -> None:
        assert clean_html("<p>Hello   World</p>") == "Hello World"
        assert clean_html("Hello\n\tWorld") == "Hello World"

    def test_removes_strong_em_tags(self) -> None:
        assert clean_html("<strong>Bold</strong> and <em>italic</em>") == "Bold and italic"

    def test_handles_empty_string(self) -> None:
        assert clean_html("") == ""
        assert clean_html(None) == ""

    def test_handles_no_html(self) -> None:
        assert clean_html("Plain text") == "Plain text"

    def test_handles_malformed_html(self) -> None:
        assert clean_html("<p>Unclosed tag") == "Unclosed tag"
        # Angle brackets without valid tag structure are treated as tags
        assert clean_html("Text < with brackets >") == "Text"


class TestIsEnglish:
    """Tests for is_english function."""

    def test_english_text(self) -> None:
        assert is_english("This is a simple English sentence.") is True
        assert is_english("The quick brown fox jumps over the lazy dog.") is True
        assert is_english("We are looking for a Python developer with experience.") is True

    def test_non_english_text(self) -> None:
        # French
        assert is_english("Ceci est une phrase en français.") is False
        # German
        assert is_english("Dies ist ein deutscher Satz.") is False
        # Spanish
        assert is_english("Esta es una frase en español.") is False
        # Chinese
        assert is_english("这是中文句子。") is False

    def test_mixed_text_mostly_english(self) -> None:
        # Mostly English with some non-ASCII
        assert is_english("This is English with some café and naïve words.") is True

    def test_short_text(self) -> None:
        # Very short text may not have enough stopwords
        assert is_english("Hi") is False
        assert is_english("Hello") is False
        assert is_english("The") is False

    def test_empty_string(self) -> None:
        assert is_english("") is False
        assert is_english(None) is False

    def test_code_like_text(self) -> None:
        # Code has high ASCII but few stopwords
        assert is_english("def func(x): return x + 1") is False

    def test_numbers_and_symbols(self) -> None:
        assert is_english("12345 $%^&*()") is False