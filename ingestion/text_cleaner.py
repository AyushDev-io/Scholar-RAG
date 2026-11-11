"""Text cleaning and normalization for academic paper documents."""
import re
from typing import List, Optional


def normalize_whitespace(text: str) -> str:
    """
    Normalizes excessive horizontal whitespace (tabs, consecutive spaces)
    while preserving standard single space and meaningful newlines.
    """
    if not text:
        return ""
    # Replace non-breaking spaces and unusual space chars with standard space
    text = re.sub(r"[\u00A0\u2000-\u200B\u202F\u205F\u3000]", " ", text)
    # Collapse multiple spaces or tabs into a single space on the same line
    text = re.sub(r"[ \t]+", " ", text)
    # Strip whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    # Remove lines that are purely empty beyond double blank lines
    cleaned_lines = []
    consecutive_empty = 0
    for line in lines:
        if not line:
            consecutive_empty += 1
            if consecutive_empty <= 1:  # Allow at most one empty line (paragraph separation)
                cleaned_lines.append("")
        else:
            consecutive_empty = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def fix_hyphenated_linebreaks(text: str) -> str:
    """
    Reconstructs words split across lines with hyphens (e.g. 'infor-\nmation' -> 'information').
    Preserves deliberate hyphens like 'state-of-the-art'.
    """
    # Replace word ending in hyphen, newline, lowercase word continuation
    return re.sub(r"(\b[A-Za-z]+)-\n([a-z]+\b)", r"\1\2", text)


def remove_repeated_headers_footers(page_texts: List[str]) -> List[str]:
    """
    Detects and strips repetitive page headers and footers across document pages.
    Common patterns in arXiv papers:
    - 'arXiv:xxxx.xxxxx [cs.XX] DD Mmm YYYY'
    - 'Preprint. Under review.'
    - Isolated page numbers at bottom or top of page.
    """
    if not page_texts:
        return []

    cleaned_pages = []
    # Regular expressions for obvious arXiv headers / footers
    arxiv_header_regex = re.compile(
        r"^arXiv:\d{4}\.\d{4,5}(v\d+)?\s*\[[a-zA-Z0-9\.\-]+\]\s*\d{1,2}\s+[A-Za-z]+\s+\d{4}",
        re.IGNORECASE
    )
    conf_preprint_regex = re.compile(
        r"^(Preprint\.|Under review|Published as a conference paper at|Submitted to).*",
        re.IGNORECASE
    )
    isolated_page_num_regex = re.compile(r"^\s*\d{1,4}\s*$")

    for page in page_texts:
        lines = page.split("\n")
        if not lines:
            cleaned_pages.append("")
            continue

        start_idx = 0
        end_idx = len(lines)

        # Check top lines for header
        while start_idx < len(lines) and start_idx < 3:
            line_str = lines[start_idx].strip()
            if arxiv_header_regex.match(line_str) or conf_preprint_regex.match(line_str) or isolated_page_num_regex.match(line_str):
                start_idx += 1
            else:
                break

        # Check bottom lines for footer / page numbers
        while end_idx > start_idx and end_idx > len(lines) - 3:
            line_str = lines[end_idx - 1].strip()
            if isolated_page_num_regex.match(line_str) or conf_preprint_regex.match(line_str):
                end_idx -= 1
            else:
                break

        retained = lines[start_idx:end_idx]
        cleaned_pages.append("\n".join(retained))

    return cleaned_pages


def clean_text(raw_text: str) -> str:
    r"""
    Complete text cleaning pipeline:
    - Normalizes unicode and whitespace.
    - Resolves hyphenated linebreaks.
    - Preserves mathematical symbols ($x$, \alpha, \sum, =, <, >, etc.).
    - Preserves numerical figures and citations.
    """
    if not raw_text:
        return ""

    # Fix hyphenated words across linebreaks
    text = fix_hyphenated_linebreaks(raw_text)

    # Normalize whitespace while preserving paragraphs
    text = normalize_whitespace(text)

    return text
