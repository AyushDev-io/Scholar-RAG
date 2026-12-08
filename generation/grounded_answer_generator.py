"""Grounded answer generation orchestrating Hybrid RRF retrieval, context budgeting,
and explicit citation prompt execution (Phase 4B).
"""
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from configs.config import get_settings
from configs.logger import setup_logger, OperationTimer
from retrieval.dense_retriever import RetrievedChunk
from retrieval.hybrid_retriever import HybridRetriever, get_hybrid_retriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from generation.llm_interface import LLMInterface
from generation.ollama_provider import OllamaProvider
from generation.citation_validator import CitationValidator, CitationSummary, CitationRecord

logger = setup_logger("grounded_answer_generator")

# Canonical abstention token and phrase
INSUFFICIENT_EVIDENCE_REFUSAL = "INSUFFICIENT_EVIDENCE"

# Strict system prompt enforcing grounded reasoning, explicit citations, multi-chunk synthesis, and reliable refusal
GROUNDED_SYSTEM_PROMPT = """You are a rigorous, academic research assistant for machine learning and natural language processing.
Your task is to answer the user's question based EXCLUSIVELY and DIRECTLY on the provided research paper contexts.

Strict Instructions:
1. Thorough Evidence Inspection:
   - Read ALL provided passages carefully before formulating your response.
   - For multi-part questions or questions covering multiple concepts, identify which passage supports each distinct component.
   - Synthesize and combine complementary evidence across multiple passages into a cohesive, complete answer.
   - Do NOT assume evidence is missing simply because it does not all appear in a single passage.

2. Explanatory Grounded Answers:
   - Provide a complete, clear, and explanatory answer written in full sentences whenever sufficient evidence exists in the context.
   - Answer every component and clause of the user's question.

3. Explicit Inline Citations:
   - Every substantive factual claim or statement MUST include an inline citation citing the supporting document in the exact format:
     [Doc {index} | ID: {chunk_id}]
     Example: "LoRA reduces trainable parameters by freezing the pre-trained weights [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]."
   - Ensure the document index number [Doc {index}] matches the exact document block header from which you retrieved the claim.
   - Place citation tags immediately after the specific claims they substantiate.
   - NEVER output only a citation tag. A citation tag alone is not an answer. You must write an explanatory answer and place citation tags immediately after the claims they support.
   - Never invent, hallucinate, or alter chunk IDs or document indices.

4. Abstention Criterion:
   - If and ONLY if the provided context as a whole genuinely does not contain sufficient factual evidence to answer the question, reply with EXACTLY and ONLY the following refusal token:
     INSUFFICIENT_EVIDENCE
   - Do NOT output INSUFFICIENT_EVIDENCE if you can answer the question or any core part of it from the context.
   - Do NOT preface an answer with INSUFFICIENT_EVIDENCE if you proceed to explain or provide information. If you answer, write ONLY the answer.
   - If truly unanswerable, do not explain or apologize; output ONLY: INSUFFICIENT_EVIDENCE

5. Strict Grounding:
   - Do not introduce outside knowledge or facts not present in the context passages."""


class ContextBudgetInfo(BaseModel):
    """Metadata regarding context construction and token budget."""
    total_candidate_chunks: int = 0
    included_chunks_count: int = 0
    omitted_chunks_count: int = 0
    estimated_context_tokens: int = 0
    max_context_tokens: int = 3200
    included_chunk_ids: List[str] = Field(default_factory=list)
    omitted_chunk_ids: List[str] = Field(default_factory=list)


class GroundedAnswerRecord(BaseModel):
    """Structured record of a grounded generation query response."""
    question: str
    answer: str
    raw_response: str
    abstained: bool
    refusal_reason: Optional[str] = None
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    context_budget: ContextBudgetInfo
    citation_summary: CitationSummary
    retrieval_latency: float = 0.0
    rerank_latency: float = 0.0
    generation_latency: float = 0.0
    total_latency: float = 0.0


class GroundedAnswerGenerator:
    """
    Production grounded answer generator integrating:
    - Default Hybrid RRF retrieval (k_rrf=60, top_k=10).
    - Optional Cross-Encoder reranking.
    - Explicit context budgeting with token ceiling and chunk tracking.
    - Strict citation prompting and canonical abstention detection.
    - Three-level citation validation.
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        llm: Optional[LLMInterface] = None,
        validator: Optional[CitationValidator] = None,
        top_k: int = 10,
        max_context_tokens: int = 3200,
        enable_reranker: bool = False
    ):
        settings = get_settings()
        self.retriever = retriever or get_hybrid_retriever()
        self.reranker = reranker
        self.llm = llm or OllamaProvider()
        self.validator = validator or CitationValidator()
        self.top_k = top_k
        self.max_context_tokens = max_context_tokens
        self.enable_reranker = enable_reranker

    def estimate_tokens(self, text: str) -> int:
        """
        Estimates token count conservatively.
        Uses 1 token ≈ 4 characters (standard approximation for English ML text).
        """
        return max(1, len(text) // 4)

    def format_context(
        self,
        chunks: List[RetrievedChunk],
        max_tokens: Optional[int] = None
    ) -> Tuple[str, ContextBudgetInfo, List[RetrievedChunk]]:
        """
        Formats retrieved chunks into explicit document contexts:
        [Doc {i} | ID: {chunk_id} | Paper: {title} | Section: {section}]
        {text}

        Monitors token budget and reports included vs omitted chunks.
        """
        budget_limit = max_tokens or self.max_context_tokens
        included_chunks: List[RetrievedChunk] = []
        omitted_chunks: List[RetrievedChunk] = []
        context_blocks: List[str] = []

        running_tokens = 0

        for i, chunk in enumerate(chunks, 1):
            authors_str = ", ".join(chunk.authors[:3])
            if len(chunk.authors) > 3:
                authors_str += " et al."

            header = (
                f"[Doc {i} | ID: {chunk.chunk_id} | Paper: {chunk.title} | "
                f"Section: {chunk.section} | Authors: {authors_str}]"
            )
            block = f"{header}\n{chunk.text.strip()}"
            block_tokens = self.estimate_tokens(block)

            # Check if adding this block exceeds budget limit (allow at least 1 chunk)
            if running_tokens + block_tokens > budget_limit and len(included_chunks) > 0:
                omitted_chunks.append(chunk)
            else:
                included_chunks.append(chunk)
                context_blocks.append(block)
                running_tokens += block_tokens

        formatted_context_str = "\n\n--------------------\n\n".join(context_blocks)

        budget_info = ContextBudgetInfo(
            total_candidate_chunks=len(chunks),
            included_chunks_count=len(included_chunks),
            omitted_chunks_count=len(omitted_chunks),
            estimated_context_tokens=running_tokens,
            max_context_tokens=budget_limit,
            included_chunk_ids=[c.chunk_id for c in included_chunks],
            omitted_chunk_ids=[c.chunk_id for c in omitted_chunks]
        )

        return formatted_context_str, budget_info, included_chunks

    def build_user_prompt(self, question: str, formatted_context: str) -> str:
        """Constructs prompt containing formatted context blocks and user question."""
        if not formatted_context.strip():
            return f"Context from retrieved papers:\n[No relevant context available]\n\nQuestion: {question}"

        return (
            f"Context from retrieved papers:\n\n{formatted_context}\n\n"
            f"--------------------\n\n"
            f"Question: {question}\n\n"
            f"Write a complete, explanatory answer to the question based on the context above. "
            f"Every factual claim must have an inline citation in the format [Doc {{i}} | ID: {{chunk_id}}]. "
            f"Never output only a citation tag without an explanatory answer. "
            f"If unanswerable from the context, reply ONLY with INSUFFICIENT_EVIDENCE:"
        )

    def parse_abstention(self, response_text: str) -> Tuple[bool, Optional[str]]:
        """
        Determines whether the model abstained from answering.
        Matches exact token INSUFFICIENT_EVIDENCE or canonical variations.
        Distinguishes explicit refusal from informative prose that mentions the term
        or answers that accidentally prepend INSUFFICIENT_EVIDENCE before delivering
        a substantive cited answer.
        """
        cleaned = response_text.strip().strip('"').strip("'").strip("`").strip(".")

        # Exact match
        if cleaned.upper() == INSUFFICIENT_EVIDENCE_REFUSAL:
            return True, INSUFFICIENT_EVIDENCE_REFUSAL

        # Startswith or short response check (< 50 characters containing refusal)
        if len(cleaned) < 50:
            if INSUFFICIENT_EVIDENCE_REFUSAL in cleaned.upper():
                return True, INSUFFICIENT_EVIDENCE_REFUSAL
            if "INSUFFICIENT EVIDENCE" in cleaned.upper():
                return True, "INSUFFICIENT_EVIDENCE"
            if "NOT ENOUGH EVIDENCE" in cleaned.upper():
                return True, "INSUFFICIENT_EVIDENCE"
            if "CANNOT BE ANSWERED" in cleaned.upper():
                return True, "INSUFFICIENT_EVIDENCE"

        # Check for standalone single-sentence refusals
        if cleaned.upper().startswith("BASED ON THE RETRIEVED PAPERS, THERE IS INSUFFICIENT EVIDENCE") and len(cleaned) < 120:
            return True, "INSUFFICIENT_EVIDENCE"

        # Regex check for leading refusal
        match = re.match(r"^\s*INSUFFICIENT_EVIDENCE\b(?:\s*[:\-\.]\s*)?", cleaned, re.IGNORECASE)
        if match:
            # Check what follows the refusal token
            remainder = cleaned[match.end():].strip()
            # If nothing follows or only a brief negative explanation (< 100 chars), it's a true refusal
            if not remainder or len(remainder) < 60:
                return True, INSUFFICIENT_EVIDENCE_REFUSAL
            
            # If the remainder contains citation markers (e.g. [Doc ...]), the model provided
            # a substantive answer despite the leading prefix token. Do NOT abstain!
            if re.search(r"\[\s*Doc(?:ument)?\s+\d+", remainder, re.IGNORECASE) or re.search(r"\[\s*ID:\s*", remainder, re.IGNORECASE):
                logger.info("Leading INSUFFICIENT_EVIDENCE detected, but substantive answer with citations followed. Overriding refusal.")
                return False, None

            # If the remainder is an explanation of why evidence is insufficient without citations, it's a true refusal
            if any(phrase in remainder.upper() for phrase in [
                "DOES NOT CONTAIN", "DOES NOT MENTION", "DOES NOT SPECIFY",
                "DOES NOT PROVIDE", "NO INFORMATION", "NOT POSSIBLE TO ANSWER",
                "CANNOT BE ANSWERED", "NO EVIDENCE"
            ]):
                return True, INSUFFICIENT_EVIDENCE_REFUSAL

            # Default for leading refusal token
            return True, INSUFFICIENT_EVIDENCE_REFUSAL

        return False, None

    def answer_question(
        self,
        question: str,
        top_k: Optional[int] = None,
        rerank: Optional[bool] = None
    ) -> GroundedAnswerRecord:
        """
        Executes end-to-end grounded generation pipeline:
        1. Retrieval: Hybrid RRF top-10.
        2. Reranking (optional): Cross-encoder rerank.
        3. Context formatting & budget management.
        4. Generation: LLM call with strict prompt.
        5. Abstention detection: parses canonical refusal.
        6. Citation validation: Levels 1, 2, and 3.
        """
        start_total = time.perf_counter()
        k = top_k or self.top_k
        do_rerank = self.enable_reranker if rerank is None else rerank

        # 1. Retrieval
        ret_start = time.perf_counter()
        retrieved_chunks = self.retriever.retrieve(query=question, top_k=k)
        ret_latency = time.perf_counter() - ret_start

        # 2. Optional Reranking
        rerank_latency = 0.0
        candidate_chunks = retrieved_chunks
        if do_rerank and self.reranker:
            rerank_start = time.perf_counter()
            candidate_chunks = self.reranker.rerank(
                query=question,
                candidates=retrieved_chunks,
                top_k=k
            )
            rerank_latency = time.perf_counter() - rerank_start

        # 3. Context Construction & Token Budgeting
        formatted_context, budget_info, included_chunks = self.format_context(
            chunks=candidate_chunks,
            max_tokens=self.max_context_tokens
        )

        user_prompt = self.build_user_prompt(question, formatted_context)

        # 4. LLM Generation
        gen_start = time.perf_counter()
        llm_response = self.llm.generate(
            prompt=user_prompt,
            system_prompt=GROUNDED_SYSTEM_PROMPT
        )
        gen_latency = time.perf_counter() - gen_start
        total_latency = time.perf_counter() - start_total

        raw_text = llm_response.content.strip()

        # 5. Abstention Parsing
        abstained, refusal_reason = self.parse_abstention(raw_text)

        # 6. Citation Validation
        # If abstained, citations are not expected; otherwise validate against included chunks
        if abstained:
            citation_summary = CitationSummary(
                total_citations=0,
                valid_citations_count=0,
                invalid_citations_count=0,
                citation_validity_rate=0.0,
                citation_precision=0.0,
                unsupported_claims_count=0,
                level2_lexical_relevance_rate=0.0,
                level3_status="not_evaluated",
                citations=[]
            )
            final_answer = INSUFFICIENT_EVIDENCE_REFUSAL
        else:
            citation_summary = self.validator.validate_answer_citations(
                answer_text=raw_text,
                context_chunks=included_chunks
            )
            final_answer = raw_text

        logger.info(
            f"Grounded answer processed for '{question[:45]}...' | "
            f"Abstained: {abstained} | Citations: {citation_summary.total_citations} "
            f"(Valid: {citation_summary.valid_citations_count}) | Total Latency: {total_latency:.2f}s"
        )

        return GroundedAnswerRecord(
            question=question,
            answer=final_answer,
            raw_response=raw_text,
            abstained=abstained,
            refusal_reason=refusal_reason,
            retrieved_chunks=included_chunks,
            context_budget=budget_info,
            citation_summary=citation_summary,
            retrieval_latency=round(ret_latency, 4),
            rerank_latency=round(rerank_latency, 4),
            generation_latency=round(gen_latency, 4),
            total_latency=round(total_latency, 4)
        )

