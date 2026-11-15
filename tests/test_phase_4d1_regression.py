"""Regression tests for Phase 4D.1 Citation Parsing and Grounded Generation."""
import pytest
from unittest.mock import MagicMock

from retrieval.dense_retriever import RetrievedChunk
from generation.citation_validator import (
    CitationValidator,
    CitationRecord,
    CitationSummary,
    FULL_CITATION_PATTERN,
    RAW_CHUNK_ID_PATTERN,
)
from generation.grounded_answer_generator import (
    GroundedAnswerGenerator,
    GROUNDED_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_REFUSAL,
)
from generation.llm_interface import LLMResponse


def make_chunk(
    chunk_id: str,
    title: str = "Test Paper",
    section: str = "Abstract",
    text: str = "Test text content discussing parameter efficiency.",
    arxiv_id: str = "2611.14397"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        arxiv_id=arxiv_id,
        chunk_index=1,
        title=title,
        authors=["Author A"],
        section=section,
        page_start=1,
        page_end=2,
        text=text,
        similarity_score=0.9
    )


class TestPhase4D1CitationParsing:
    """Regression tests verifying canonical chunk ID parsing with '#' character."""

    def test_canonical_chunk_id_with_hash(self):
        validator = CitationValidator()
        chunk = make_chunk(chunk_id="2611.14397#c1_be58ee527444f3a2")
        text = "LoRA is parameter-efficient [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]."
        citations = validator.parse_citations(text, [chunk])

        assert len(citations) == 1
        assert citations[0].doc_index == 1
        assert citations[0].chunk_id == "2611.14397#c1_be58ee527444f3a2"

    def test_f001_exact_pilot_citation_validation(self):
        validator = CitationValidator()
        chunk = make_chunk(
            chunk_id="2611.14397#c1_be58ee527444f3a2",
            text="low - rank adaptation ( lora ) is the de facto method for parameter - efficient finetuning"
        )
        # Exact generated text from Phase 4D pilot
        raw_answer = (
            "Low-Rank Adaptation (LoRA) is a method for parameter-efficient fine-tuning of large neural networks, "
            "achieving strong task adaptation with minimal trainable parameters and low optimization cost. "
            "It augments pre-trained weight matrices \( w \) with low-rank adapters \( b \), keeping \( w \) frozen. "
            "Empirically, LoRA matches the performance of full fine-tuning while training only a small fraction of the parameters. "
            "[Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]"
        )
        summary = validator.validate_answer_citations(raw_answer, [chunk])

        assert summary.total_citations == 1
        assert summary.valid_citations_count == 1
        assert summary.invalid_citations_count == 0
        assert summary.citation_validity_rate == 1.0
        assert summary.citations[0].level1_valid is True
        assert summary.citations[0].chunk_id == "2611.14397#c1_be58ee527444f3a2"

    def test_raw_canonical_chunk_id_with_hash(self):
        validator = CitationValidator()
        chunk = make_chunk(chunk_id="2611.14397#c1_be58ee527444f3a2")
        text = "Direct chunk reference [2611.14397#c1_be58ee527444f3a2] is supported."
        citations = validator.parse_citations(text, [chunk])

        assert len(citations) == 1
        assert citations[0].chunk_id == "2611.14397#c1_be58ee527444f3a2"
        assert citations[0].doc_index == 1

    def test_reject_arbitrary_hash_characters(self):
        validator = CitationValidator()
        chunk = make_chunk(chunk_id="2611.14397#c1_be58ee527444f3a2")
        # Text with hashtag or markdown header in brackets should not match raw chunk ID
        text = "This is a tag [#hashtag] and a section [#section-1]."
        citations = validator.parse_citations(text, [chunk])

        assert len(citations) == 0

    def test_multiple_canonical_citations(self):
        validator = CitationValidator()
        chunks = [
            make_chunk(chunk_id="2611.14399#c7_847bb5ca5e67c20e"),
            make_chunk(chunk_id="2611.14399#c13_00f750b27115229f")
        ]
        text = (
            "REAL loss addresses covariance bias [Doc 1 | ID: 2611.14399#c7_847bb5ca5e67c20e] "
            "and was evaluated on Llama-3 [Doc 2 | ID: 2611.14399#c13_00f750b27115229f]."
        )
        summary = validator.validate_answer_citations(text, chunks)

        assert summary.total_citations == 2
        assert summary.valid_citations_count == 2
        assert summary.citation_validity_rate == 1.0


class TestPhase4D1PromptAndGenerationReliability:
    """Tests verifying prompt rules, degenerate generation prevention, and response handling."""

    def test_system_prompt_rules_present(self):
        prompt = GROUNDED_SYSTEM_PROMPT
        # 1. Mandatory factual claim citations
        assert "inline citation" in prompt
        # 2. Citation-only output prohibited
        assert "NEVER output only a citation tag" in prompt
        assert "A citation tag alone is not an answer" in prompt
        # 3. Exact refusal marker
        assert INSUFFICIENT_EVIDENCE_REFUSAL in prompt
        # 4. No outside knowledge
        assert "Do not introduce outside knowledge" in prompt

    def test_user_prompt_instruction_present(self):
        generator = GroundedAnswerGenerator(retriever=MagicMock(), llm=MagicMock())
        user_prompt = generator.build_user_prompt("What is LoRA?", "Context text...")
        assert "Never output only a citation tag without an explanatory answer." in user_prompt
        assert "Write a complete, explanatory answer" in user_prompt

    def test_response_handling_normal_with_citations(self):
        generator = GroundedAnswerGenerator(retriever=MagicMock(), llm=MagicMock())
        answer = "LoRA freezes weights [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]."
        abstained, reason = generator.parse_abstention(answer)
        assert abstained is False
        assert reason is None

    def test_response_handling_refusal(self):
        generator = GroundedAnswerGenerator(retriever=MagicMock(), llm=MagicMock())
        abstained, reason = generator.parse_abstention("INSUFFICIENT_EVIDENCE")
        assert abstained is True
        assert reason == "INSUFFICIENT_EVIDENCE"

    def test_response_handling_citation_only_not_refusal(self):
        generator = GroundedAnswerGenerator(retriever=MagicMock(), llm=MagicMock())
        # A degenerate citation-only response is an incomplete answer, NOT an explicit abstention
        citation_only = "[Doc 1 | ID: 2611.14459#c1_fa47d0c66b4a1eee]"
        abstained, reason = generator.parse_abstention(citation_only)
        assert abstained is False

