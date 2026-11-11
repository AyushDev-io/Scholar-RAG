"""Unit tests for text cleaning and normalization."""
import pytest
from ingestion.text_cleaner import (
    clean_text,
    normalize_whitespace,
    fix_hyphenated_linebreaks,
    remove_repeated_headers_footers,
)


def test_normalize_whitespace():
    raw = "This   is   a    test   string   with   multiple    spaces."
    expected = "This is a test string with multiple spaces."
    assert normalize_whitespace(raw) == expected


def test_excessive_blank_lines():
    raw = "Paragraph 1\n\n\n\n\nParagraph 2\n\n\n\nParagraph 3"
    cleaned = normalize_whitespace(raw)
    assert cleaned == "Paragraph 1\n\nParagraph 2\n\nParagraph 3"


def test_fix_hyphenated_linebreaks():
    raw = "This is an infor-\nmation re-\ntrieval test with state-of-the-art model."
    fixed = fix_hyphenated_linebreaks(raw)
    assert "information" in fixed
    assert "retrieval" in fixed
    assert "state-of-the-art" in fixed


def test_preservation_of_math_and_numbers():
    text = "We optimize L = \\sum_{i=1}^N (y_i - f(x_i))^2 where alpha=0.001 and dim=768."
    cleaned = clean_text(text)
    assert "\\sum_{i=1}^N" in cleaned
    assert "alpha=0.001" in cleaned
    assert "dim=768" in cleaned


def test_repeated_headers_footers_removal():
    pages = [
        "arXiv:2301.00001v1 [cs.LG] 1 Jan 2023\nIntroduction text of paper\n1",
        "arXiv:2301.00001v1 [cs.LG] 1 Jan 2023\nMethodology text of paper\n2",
        "Preprint. Under review.\nResults text of paper\n3",
    ]
    cleaned_pages = remove_repeated_headers_footers(pages)
    assert len(cleaned_pages) == 3
    for p in cleaned_pages:
        assert "arXiv:2301.00001v1" not in p
        assert not p.strip().endswith("1")
        assert not p.strip().endswith("2")
        assert not p.strip().endswith("3")
    assert "Introduction text of paper" in cleaned_pages[0]
    assert "Methodology text of paper" in cleaned_pages[1]
    assert "Results text of paper" in cleaned_pages[2]


def test_empty_and_whitespace_only():
    assert clean_text("") == ""
    assert clean_text("   \n\t   \n  ") == ""

