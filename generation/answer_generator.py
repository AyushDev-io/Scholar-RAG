"""Baseline RAG answer generation orchestrating retrieval, context formatting, and prompt execution."""
import re
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from configs.config import get_settings
from configs.logger import setup_logger, OperationTimer
from retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from generation.llm_interface import LLMInterface
from generation.ollama_provider import OllamaProvider

logger = setup_logger("answer_generator")

SYSTEM_PROMPT = """You are a rigorous, academic research assistant for machine learning literature.
Your task is to answer the user's question based EXCLUSIVELY on the provided research paper contexts.

Strict Instructions:
1. Answer ONLY using information explicitly stated in the context.
2. If the context does not contain sufficient evidence to answer the question, state: "Based on the retrieved papers, there is insufficient evidence to answer this question."
3. Never invent, extrapolate, or hallucinate facts, numbers, equations, or citations.
4. Distinguish between direct evidence ("The authors report that...") and logical inference.
5. Every claim must cite its source in brackets using the paper title or arXiv ID and section (e.g., [Title, arXiv:XXXX.XXXX, Section]).
6. Do NOT invent or mention citations from outside the provided context."""


class GeneratedAnswer(BaseModel):
    """Complete record of a RAG question answering response."""
    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    citations: List[Dict[str, str]]
    retrieval_latency: float
    generation_latency: float
    total_latency: float


class BaselineAnswerGenerator:
    """End-to-end Naive RAG pipeline."""

    def __init__(
        self,
        retriever: Optional[DenseRetriever] = None,
        llm: Optional[LLMInterface] = None,
        top_k: int = 5
    ):
        settings = get_settings()
        self.retriever = retriever or DenseRetriever()
        self.llm = llm or OllamaProvider()
        self.top_k = top_k or settings.retrieval.top_k

    def build_context_prompt(self, question: str, chunks: List[RetrievedChunk]) -> str:
        """Constructs context string from retrieved chunks and appends user question."""
        if not chunks:
            return f"Context:\nNo relevant context was found.\n\nQuestion: {question}"

        context_blocks = []
        for i, chunk in enumerate(chunks, 1):
            authors_str = ", ".join(chunk.authors[:3])
            if len(chunk.authors) > 3:
                authors_str += " et al."
            header = (
                f"[Document {i}] arXiv:{chunk.arxiv_id} | Title: {chunk.title} | "
                f"Section: {chunk.section} | Pages {chunk.page_start}-{chunk.page_end}"
            )
            context_blocks.append(f"{header}\n{chunk.text}")

        all_context = "\n\n--------------------\n\n".join(context_blocks)
        user_prompt = (
            f"Context from retrieved papers:\n\n{all_context}\n\n"
            f"--------------------\n\n"
            f"Question: {question}\n\n"
            f"Provide a clear, evidence-based answer following all citation guidelines:"
        )
        return user_prompt

    def extract_citations(self, answer_text: str, chunks: List[RetrievedChunk]) -> List[Dict[str, str]]:
        """Identifies cited arXiv papers from retrieved chunks."""
        citations = []
        seen_ids = set()

        for chunk in chunks:
            # Check if arxiv_id or title appears in answer or was retrieved
            if chunk.arxiv_id not in seen_ids:
                if chunk.arxiv_id in answer_text or chunk.title.lower() in answer_text.lower():
                    citations.append({
                        "arxiv_id": chunk.arxiv_id,
                        "title": chunk.title,
                        "section": chunk.section,
                        "similarity_score": str(chunk.similarity_score)
                    })
                    seen_ids.add(chunk.arxiv_id)

        # Do NOT inject false citations if the answer found insufficient evidence or didn't cite anything
        if not citations:
            logger.info("No explicit citations found in generated answer text.")

        return citations

    def answer_question(self, question: str, top_k: Optional[int] = None) -> GeneratedAnswer:
        """
        Executes Question -> Dense Retrieval -> Prompt Construction -> LLM -> Citations.
        """
        start_total = time.perf_counter()
        k = top_k or self.top_k

        # 1. Retrieval
        ret_start = time.perf_counter()
        chunks = self.retriever.retrieve(question, top_k=k)
        ret_latency = time.perf_counter() - ret_start

        # 2. Context & Prompt Construction
        prompt = self.build_context_prompt(question, chunks)

        # 3. LLM Generation
        gen_start = time.perf_counter()
        llm_response = self.llm.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT
        )
        gen_latency = time.perf_counter() - gen_start
        total_latency = time.perf_counter() - start_total

        answer_text = llm_response.content
        citations = self.extract_citations(answer_text, chunks)

        logger.info(
            f"Generated answer for '{question[:50]}...' in {total_latency:.2f}s "
            f"(Ret: {ret_latency:.2f}s, Gen: {gen_latency:.2f}s)",
            extra={
                "operation": "answer_generation",
                "status": "success",
                "retrieval_duration_s": round(ret_latency, 4),
                "generation_duration_s": round(gen_latency, 4),
                "duration_s": round(total_latency, 4),
                "num_retrieved_chunks": len(chunks),
                "num_citations": len(citations)
            }
        )

        return GeneratedAnswer(
            question=question,
            answer=answer_text,
            retrieved_chunks=chunks,
            citations=citations,
            retrieval_latency=round(ret_latency, 4),
            generation_latency=round(gen_latency, 4),
            total_latency=round(total_latency, 4)
        )

