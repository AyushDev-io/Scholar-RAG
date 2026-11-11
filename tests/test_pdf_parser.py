"""Unit tests for PDF parsing, invalid PDF handling, and section detection."""
import tempfile
from pathlib import Path
import pymupdf as fitz
import pytest

from ingestion.pdf_parser import PDFParser, identify_heading, ParsedDocument
from ingestion.downloader import PDFDownloader


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def sample_valid_pdf(temp_dir):
    """Creates a synthetic multi-page PDF using PyMuPDF."""
    pdf_path = temp_dir / "valid_sample.pdf"
    doc = fitz.open()

    # Page 1: Abstract & Intro
    page1 = doc.new_page()
    page1.insert_text((50, 72), "Sample Paper on Transformer Architectures", fontsize=16)
    page1.insert_text((50, 120), "Abstract", fontsize=12)
    page1.insert_text((50, 140), "This paper studies transformers in natural language processing.", fontsize=10)
    page1.insert_text((50, 180), "Introduction", fontsize=12)
    page1.insert_text((50, 200), "Language models have revolutionized natural language understanding.", fontsize=10)

    # Page 2: Methodology & Conclusion
    page2 = doc.new_page()
    page2.insert_text((50, 72), "Methodology", fontsize=12)
    page2.insert_text((50, 92), "We utilize a standard multi-head attention mechanism.", fontsize=10)
    page2.insert_text((50, 150), "Conclusion", fontsize=12)
    page2.insert_text((50, 170), "In conclusion, our approach achieves competitive performance.", fontsize=10)
    page2.insert_text((50, 230), "References", fontsize=12)
    page2.insert_text((50, 250), "[1] Vaswani et al. Attention is all you need. 2017.", fontsize=10)

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_section_heading_identification():
    assert identify_heading("Abstract") == "Abstract"
    assert identify_heading("1 Introduction") == "Introduction"
    assert identify_heading("2. Related Work") == "Related Work"
    assert identify_heading("3 Methodology") == "Methodology"
    assert identify_heading("IV. Experiments") == "Experiments"
    assert identify_heading("5 Results and Discussion") == "Results"
    assert identify_heading("6 Conclusion") == "Conclusion"
    assert identify_heading("References") == "References"

    # Non-headings
    assert identify_heading("This is a normal paragraph discussing results.") is None
    assert identify_heading("In this section, we introduce our methods.") is None
    assert identify_heading("Table 1. Experimental Results.") is None


def test_parse_valid_pdf(sample_valid_pdf, temp_dir):
    parser = PDFParser(processed_dir=temp_dir)
    parsed_doc = parser.parse_pdf(
        sample_valid_pdf,
        arxiv_id="2301.11111",
        title="Sample Paper on Transformer Architectures"
    )

    assert parsed_doc.arxiv_id == "2301.11111"
    assert parsed_doc.total_pages == 2
    assert len(parsed_doc.pages) == 2
    assert parsed_doc.pages[0].page_number == 1
    assert parsed_doc.pages[1].page_number == 2

    # Check sections detected
    detected_sections = [s.section for s in parsed_doc.sections]
    assert "Abstract" in detected_sections
    assert "Introduction" in detected_sections
    assert "Methodology" in detected_sections
    assert "Conclusion" in detected_sections
    assert "References" in detected_sections


def test_invalid_pdf_validation(temp_dir):
    downloader = PDFDownloader(output_dir=temp_dir)

    # 1. Non-existent file
    valid, err = downloader.validate_pdf(temp_dir / "non_existent.pdf")
    assert not valid
    assert "does not exist" in err

    # 2. Corrupt file with wrong header
    corrupt_path = temp_dir / "corrupt.pdf"
    corrupt_path.write_bytes(b"NOT A REAL PDF FILE CONTENTS AND VERY SHORT")
    valid, err = downloader.validate_pdf(corrupt_path)
    assert not valid

    # 3. 0-byte file
    empty_path = temp_dir / "empty.pdf"
    empty_path.write_bytes(b"")
    valid, err = downloader.validate_pdf(empty_path)
    assert not valid
    assert "too small" in err


def test_empty_document_exception(mocker, temp_dir):
    parser = PDFParser(processed_dir=temp_dir)
    empty_pdf = temp_dir / "empty_doc.pdf"
    empty_pdf.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF")

    mock_doc = mocker.MagicMock()
    mock_doc.__len__.return_value = 0
    mocker.patch("ingestion.pdf_parser.fitz.open", return_value=mock_doc)

    with pytest.raises(ValueError, match="0 pages"):
        parser.parse_pdf(empty_pdf, arxiv_id="2301.00000")
