"""Unit tests for GroundedAnswerGenerator and CitationValidator."""
from unittest.mock import MagicMock, patch

from retrieval.dense_retriever import RetrievedChunk
from generation.llm_interface import LLMResponse
from generation.ollama_provider import OllamaProvider
from generation.citation_validator import CitationValidator
from generation.grounded_answer_generator import (
    GroundedAnswerGenerator,
    GROUNDED_SYSTEM_PROMPT,
)


def create_sample_chunk(
    chunk_id: str = "2401.00001v1_chunk_1",
    arxiv_id: str = "2401.00001",
    chunk_index: int = 1,
    title: str = "Sample ML Paper",
    section: str = "Introduction",
    text: str = "Low-rank adaptation reduces fine-tuning parameters by freezing the pre-trained weights.",
    score: float = 0.95
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        arxiv_id=arxiv_id,
        chunk_index=chunk_index,
        title=title,
        authors=["Alice Smith", "Bob Jones"],
        section=section,
        page_start=1,
        page_end=2,
        text=text,
        similarity_score=score
    )


class TestCitationValidator:
    """Tests for Level 1, Level 2, and Level 3 citation validation."""

    def test_parse_citations_full_format(self):
        validator = CitationValidator()
        chunks = [
            create_sample_chunk(chunk_id="2106.09685v2_chunk_1"),
            create_sample_chunk(chunk_id="2106.09685v2_chunk_2")
        ]
        text = "LoRA freezes weights [Doc 1 | ID: 2106.09685v2_chunk_1] and introduces rank matrices [Doc 2 | ID: 2106.09685v2_chunk_2]."
        citations = validator.parse_citations(text, chunks)

        assert len(citations) == 2
        assert citations[0].doc_index == 1
        assert citations[0].chunk_id == "2106.09685v2_chunk_1"
        assert citations[1].doc_index == 2
        assert citations[1].chunk_id == "2106.09685v2_chunk_2"

    def test_parse_citations_simple_doc_format(self):
        validator = CitationValidator()
        chunks = [
            create_sample_chunk(chunk_id="2106.09685v2_chunk_1"),
            create_sample_chunk(chunk_id="2106.09685v2_chunk_2")
        ]
        text = "This approach is effective [Doc 1]. Later experiments confirm this [Doc 2]."
        citations = validator.parse_citations(text, chunks)

        assert len(citations) == 2
        assert citations[0].doc_index == 1
        assert citations[0].chunk_id == "2106.09685v2_chunk_1"
        assert citations[1].doc_index == 2
        assert citations[1].chunk_id == "2106.09685v2_chunk_2"

    def test_level1_valid_citation(self):
        validator = CitationValidator()
        chunks = [create_sample_chunk(chunk_id="2106.09685v2_chunk_1")]
        text = "Parameter efficiency is achieved [Doc 1 | ID: 2106.09685v2_chunk_1]."
        summary = validator.validate_answer_citations(text, chunks)

        assert summary.total_citations == 1
        assert summary.valid_citations_count == 1
        assert summary.invalid_citations_count == 0
        assert summary.citation_validity_rate == 1.0
        assert summary.citations[0].level1_valid is True
        assert summary.citations[0].level1_failure_reason is None

    def test_level1_out_of_bounds_index(self):
        validator = CitationValidator()
        chunks = [create_sample_chunk(chunk_id="2106.09685v2_chunk_1")]
        # Context has only 1 document, citing [Doc 5] is out of bounds
        text = "Unsupported hallucinated claim [Doc 5 | ID: 2106.09685v2_chunk_5]."
        summary = validator.validate_answer_citations(text, chunks)

        assert summary.total_citations == 1
        assert summary.valid_citations_count == 0
        assert summary.invalid_citations_count == 1
        assert summary.citation_validity_rate == 0.0
        assert summary.citations[0].level1_valid is False
        assert "out of bounds" in summary.citations[0].level1_failure_reason

    def test_level1_chunk_id_mismatch(self):
        validator = CitationValidator()
        chunks = [create_sample_chunk(chunk_id="2106.09685v2_chunk_1")]
        # Doc 1 exists, but the chunk ID does not match Doc 1's actual chunk ID
        text = "Mismatch claim [Doc 1 | ID: 9999.99999v1_chunk_99]."
        summary = validator.validate_answer_citations(text, chunks)

        assert summary.total_citations == 1
        assert summary.valid_citations_count == 0
        assert summary.citations[0].level1_valid is False
        assert "Chunk ID mismatch" in summary.citations[0].level1_failure_reason

    def test_level2_lexical_relevance_overlap(self):
        validator = CitationValidator(lexical_overlap_threshold=0.10)
        chunk = create_sample_chunk(
            chunk_id="2106.09685v2_chunk_1",
            text="Low-rank adaptation freezes model weights and injects trainable rank decomposition matrices into layers."
        )
        text = "Low-rank adaptation freezes weights while training matrices [Doc 1 | ID: 2106.09685v2_chunk_1]."
        summary = validator.validate_answer_citations(text, [chunk])

        assert summary.citations[0].level1_valid is True
        assert summary.citations[0].level2_evaluated is True
        assert summary.citations[0].level2_lexically_relevant is True
        assert summary.citations[0].level2_token_overlap_ratio > 0.10
        assert summary.level2_lexical_relevance_rate == 1.0

    def test_level2_lexical_irrelevance(self):
        validator = CitationValidator(lexical_overlap_threshold=0.30)
        chunk = create_sample_chunk(
            chunk_id="2106.09685v2_chunk_1",
            text="We evaluate image classification benchmarks on ImageNet using vision transformers with patch size 16."
        )
        # Claim about biochemistry/medicine citing vision transformer chunk
        text = "The enzymatic inhibition reaction demonstrated logarithmic decay [Doc 1 | ID: 2106.09685v2_chunk_1]."
        summary = validator.validate_answer_citations(text, [chunk])

        assert summary.citations[0].level1_valid is True
        assert summary.citations[0].level2_evaluated is True
        assert summary.citations[0].level2_lexically_relevant is False
        assert summary.level2_lexical_relevance_rate == 0.0

    def test_level3_strictly_not_evaluated(self):
        validator = CitationValidator()
        chunk = create_sample_chunk(chunk_id="2106.09685v2_chunk_1")
        text = "Valid claim text [Doc 1 | ID: 2106.09685v2_chunk_1]."
        summary = validator.validate_answer_citations(text, [chunk])

        assert summary.level3_status == "not_evaluated"
        assert summary.citations[0].level3_status == "not_evaluated"
        assert summary.citations[0].level3_entailed is None


class TestGroundedAnswerGenerator:
    """Tests for GroundedAnswerGenerator context building, token budgeting, and abstention parsing."""

    def test_format_context_structure(self):
        generator = GroundedAnswerGenerator(
            retriever=MagicMock(),
            llm=MagicMock()
        )
        chunks = [
            create_sample_chunk(chunk_id="chunk_1", title="Title A", section="Intro", text="Passage text 1"),
            create_sample_chunk(chunk_id="chunk_2", title="Title B", section="Methods", text="Passage text 2")
        ]
        context_str, budget, included = generator.format_context(chunks)

        assert len(included) == 2
        assert budget.included_chunks_count == 2
        assert budget.omitted_chunks_count == 0
        assert "[Doc 1 | ID: chunk_1 | Paper: Title A | Section: Intro" in context_str
        assert "[Doc 2 | ID: chunk_2 | Paper: Title B | Section: Methods" in context_str
        assert "Passage text 1" in context_str
        assert "Passage text 2" in context_str

    def test_context_token_budget_clipping(self):
        generator = GroundedAnswerGenerator(
            retriever=MagicMock(),
            llm=MagicMock(),
            max_context_tokens=100  # Strict small token budget
        )
        # Create 5 chunks each with ~300 chars (~75 tokens)
        long_text = "Detailed scientific analysis of machine learning transformer architectures. " * 5
        chunks = [
            create_sample_chunk(chunk_id=f"chunk_{i}", text=long_text)
            for i in range(1, 6)
        ]
        context_str, budget, included = generator.format_context(chunks, max_tokens=100)

        # Budget of 100 tokens accommodates only 1 chunk (~75 tokens + header)
        assert len(included) == 1
        assert budget.included_chunks_count == 1
        assert budget.omitted_chunks_count == 4
        assert budget.included_chunk_ids == ["chunk_1"]
        assert budget.omitted_chunk_ids == ["chunk_2", "chunk_3", "chunk_4", "chunk_5"]

    def test_parse_abstention_variations(self):
        generator = GroundedAnswerGenerator(
            retriever=MagicMock(),
            llm=MagicMock()
        )
        # Exact refusal
        abstained, reason = generator.parse_abstention("INSUFFICIENT_EVIDENCE")
        assert abstained is True
        assert reason == "INSUFFICIENT_EVIDENCE"

        # Refusal with whitespace and quotes
        abstained, reason = generator.parse_abstention('  "INSUFFICIENT_EVIDENCE" \n')
        assert abstained is True

        # Refusal with trailing period
        abstained, reason = generator.parse_abstention("INSUFFICIENT_EVIDENCE.")
        assert abstained is True

        # Standard refusal sentence
        abstained, reason = generator.parse_abstention("Based on the retrieved papers, there is insufficient evidence to answer.")
        assert abstained is True

        # Leading INSUFFICIENT_EVIDENCE followed by substantive cited text should NOT be parsed as abstention
        substantive_with_refusal_prefix = (
            "INSUFFICIENT_EVIDENCE\n\nBased on the provided context, modern continual learning agents use "
            "mechanisms such as agent harnesses and test-time parametric learning. [Doc 4 | ID: c1_fdbfa7e00c084330]"
        )
        abstained, reason = generator.parse_abstention(substantive_with_refusal_prefix)
        assert abstained is False
        assert reason is None

        # Leading INSUFFICIENT_EVIDENCE followed by genuine refusal explanation should be parsed as abstention
        refusal_with_explanation = (
            "INSUFFICIENT_EVIDENCE\n\nThe provided context does not contain information about 4D scene models "
            "or the representational complexity they face."
        )
        abstained, reason = generator.parse_abstention(refusal_with_explanation)
        assert abstained is True
        assert reason == "INSUFFICIENT_EVIDENCE"

        # Informative prose should NOT be parsed as abstention
        informative_text = (
            "The authors analyze cases where there is insufficient evidence in training sets "
            "and propose a regularized loss function [Doc 1 | ID: 2106.09685v2_chunk_1]."
        )
        abstained, reason = generator.parse_abstention(informative_text)
        assert abstained is False
        assert reason is None

    def test_answer_question_successful_generation(self):
        mock_retriever = MagicMock()
        mock_chunks = [
            create_sample_chunk(
                chunk_id="2106.09685v2_chunk_1",
                text="LoRA reduces memory by freezing base model weights."
            )
        ]
        mock_retriever.retrieve.return_value = mock_chunks

        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content="LoRA reduces memory footprint [Doc 1 | ID: 2106.09685v2_chunk_1].",
            model="qwen2.5:3b",
            latency_seconds=0.45
        )

        generator = GroundedAnswerGenerator(
            retriever=mock_retriever,
            llm=mock_llm,
            top_k=5
        )

        record = generator.answer_question("How does LoRA reduce memory?")

        assert record.abstained is False
        assert record.refusal_reason is None
        assert "LoRA reduces memory footprint" in record.answer
        assert record.citation_summary.total_citations == 1
        assert record.citation_summary.valid_citations_count == 1
        assert record.context_budget.included_chunks_count == 1

        # Verify LLM was invoked with strict system prompt
        mock_llm.generate.assert_called_once()
        call_kwargs = mock_llm.generate.call_args[1]
        assert call_kwargs["system_prompt"] == GROUNDED_SYSTEM_PROMPT
        assert "[Doc 1 | ID: 2106.09685v2_chunk_1" in call_kwargs["prompt"]

    def test_answer_question_abstention(self):
        mock_retriever = MagicMock()
        mock_chunks = [create_sample_chunk(chunk_id="chunk_1")]
        mock_retriever.retrieve.return_value = mock_chunks

        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content="INSUFFICIENT_EVIDENCE",
            model="qwen2.5:3b",
            latency_seconds=0.15
        )

        generator = GroundedAnswerGenerator(
            retriever=mock_retriever,
            llm=mock_llm
        )

        record = generator.answer_question("What is the recipe for quantum bread?")

        assert record.abstained is True
        assert record.refusal_reason == "INSUFFICIENT_EVIDENCE"
        assert record.answer == "INSUFFICIENT_EVIDENCE"
        assert record.citation_summary.total_citations == 0

    def test_empty_llm_response_raises_instead_of_blank_answer(self):
        import pytest

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [create_sample_chunk(chunk_id="chunk_1")]
        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content="   ",
            model="openai/gpt-oss-20b",
            latency_seconds=0.9,
            finish_reason="length",
        )

        generator = GroundedAnswerGenerator(retriever=mock_retriever, llm=mock_llm)
        with pytest.raises(RuntimeError, match="empty response"):
            generator.answer_question("What is LoRA?")

    def test_length_truncated_dangling_citation_is_trimmed(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [create_sample_chunk(chunk_id="2611.14399#c1_8eb9")]
        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content="Speculative decoding accelerates inference [Doc 1 | ID: 2611.14399#c1_8eb9",
            model="openai/gpt-oss-20b",
            latency_seconds=1.0,
            finish_reason="length",
        )

        generator = GroundedAnswerGenerator(retriever=mock_retriever, llm=mock_llm)
        record = generator.answer_question("How does speculative decoding accelerate inference?")
        assert record.answer == "Speculative decoding accelerates inference"
        assert "[Doc 1 | ID:" not in record.answer


class TestOllamaOptions:
    """Verifies that OllamaProvider includes num_ctx: 4096 in request payloads."""

    @patch("generation.ollama_provider.requests.post")
    @patch("generation.ollama_provider.requests.get")
    def test_generate_passes_num_ctx(self, mock_get, mock_post):
        # Mock health check and model availability
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"models": [{"name": "qwen2.5:3b"}]}

        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "response": "Test answer",
            "done": True
        }

        provider = OllamaProvider(context_window=4096)
        provider.generate("Test prompt")

        mock_post.assert_called_once()
        sent_payload = mock_post.call_args[1]["json"]
        assert sent_payload["options"]["num_ctx"] == 4096
