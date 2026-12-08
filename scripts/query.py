"""ScholarRAG CLI Demonstration & Query Interface (Phase 6B).

Orchestrates evaluated Hybrid RAG (Dense BGE + Sparse BM25 + Reciprocal Rank Fusion)
with grounded answer generation (Qwen 2.5 3B via Ollama), explicit citation audit,
and deterministic display-layer citation reconciliation.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from configs.logger import setup_logger
from retrieval.dense_retriever import RetrievedChunk
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from generation.grounded_answer_generator import (
    GroundedAnswerGenerator,
    GroundedAnswerRecord,
    INSUFFICIENT_EVIDENCE_REFUSAL,
)
from generation.citation_validator import CitationRecord, CitationSummary

logger = setup_logger("cli_query")


class ReconciledCitation(BaseModel):
    """Structured record of a display-layer reconciled citation."""
    raw_citation: str
    emitted_doc_index: Optional[int] = None
    emitted_chunk_id: Optional[str] = None
    actual_doc_index: Optional[int] = None
    actual_chunk_id: Optional[str] = None
    status: str  # "VALID_ALIGNED", "RECONCILED_SWAP", "INDEX_ONLY", "CHUNK_MISMATCH", "UNRESOLVED"
    reconciled_tag: str
    is_reconciled: bool = False
    explanation: str


def reconcile_citations(
    citations: List[CitationRecord],
    context_chunks: List[RetrievedChunk]
) -> List[ReconciledCitation]:
    """
    Deterministic display-layer citation reconciler.

    Maps canonical chunk IDs to their actual 1-based position in the prompt context.
    Detects and clarifies document index swaps (e.g., model citing Doc 3 when chunk ID
    was positioned at Doc 5) while preserving raw model output for debugging transparency.
    Never silently substitutes unrelated evidence.
    """
    chunk_id_to_doc = {chunk.chunk_id: i for i, chunk in enumerate(context_chunks, 1) if chunk.chunk_id}
    doc_to_chunk_id = {i: chunk.chunk_id for i, chunk in enumerate(context_chunks, 1)}
    num_chunks = len(context_chunks)

    reconciled_list: List[ReconciledCitation] = []

    for c in citations:
        emitted_doc = c.doc_index
        emitted_cid = c.chunk_id
        raw = c.raw_citation

        # Case 1: Chunk ID was extracted and exists in context
        if emitted_cid and emitted_cid in chunk_id_to_doc:
            actual_doc = chunk_id_to_doc[emitted_cid]
            if emitted_doc == actual_doc:
                # Perfectly aligned
                reconciled_list.append(ReconciledCitation(
                    raw_citation=raw,
                    emitted_doc_index=emitted_doc,
                    emitted_chunk_id=emitted_cid,
                    actual_doc_index=actual_doc,
                    actual_chunk_id=emitted_cid,
                    status="VALID_ALIGNED",
                    reconciled_tag=f"[Doc {actual_doc} | ID: {emitted_cid}]",
                    is_reconciled=False,
                    explanation="Exact match: document index matches canonical chunk ID position."
                ))
            else:
                # Document index swap detected
                reconciled_list.append(ReconciledCitation(
                    raw_citation=raw,
                    emitted_doc_index=emitted_doc,
                    emitted_chunk_id=emitted_cid,
                    actual_doc_index=actual_doc,
                    actual_chunk_id=emitted_cid,
                    status="RECONCILED_SWAP",
                    reconciled_tag=f"[Doc {actual_doc} (cited as Doc {emitted_doc}) | ID: {emitted_cid}]",
                    is_reconciled=True,
                    explanation=(
                        f"Index swap resolved: Model cited Doc {emitted_doc}, but canonical "
                        f"chunk ID '{emitted_cid}' is located at Context Doc {actual_doc}."
                    )
                ))

        # Case 2: Chunk ID was not extracted (or not found in context), but doc_index is valid
        elif emitted_doc is not None and 1 <= emitted_doc <= num_chunks:
            actual_cid = doc_to_chunk_id.get(emitted_doc)
            if emitted_cid is None:
                # Index only tag like [Doc 1]
                reconciled_list.append(ReconciledCitation(
                    raw_citation=raw,
                    emitted_doc_index=emitted_doc,
                    emitted_chunk_id=None,
                    actual_doc_index=emitted_doc,
                    actual_chunk_id=actual_cid,
                    status="INDEX_ONLY",
                    reconciled_tag=f"[Doc {emitted_doc} | ID: {actual_cid}]",
                    is_reconciled=True,
                    explanation=f"Backfilled canonical chunk ID '{actual_cid}' for context Doc {emitted_doc}."
                ))
            else:
                # Both specified, but chunk ID is unknown / corrupted
                reconciled_list.append(ReconciledCitation(
                    raw_citation=raw,
                    emitted_doc_index=emitted_doc,
                    emitted_chunk_id=emitted_cid,
                    actual_doc_index=emitted_doc,
                    actual_chunk_id=actual_cid,
                    status="CHUNK_MISMATCH",
                    reconciled_tag=f"[Doc {emitted_doc} | ID: {emitted_cid} (MISMATCH: Context Doc {emitted_doc} is {actual_cid})]",
                    is_reconciled=False,
                    explanation=(
                        f"Mismatch: Context Doc {emitted_doc} contains '{actual_cid}', "
                        f"but model emitted unindexed ID '{emitted_cid}'."
                    )
                ))

        # Case 3: Out of bounds or ungrounded
        else:
            reconciled_list.append(ReconciledCitation(
                raw_citation=raw,
                emitted_doc_index=emitted_doc,
                emitted_chunk_id=emitted_cid,
                actual_doc_index=None,
                actual_chunk_id=None,
                status="UNRESOLVED",
                reconciled_tag=raw,
                is_reconciled=False,
                explanation="Unresolved: Citation references an invalid document index or ungrounded chunk ID."
            ))

    return reconciled_list


def format_demo_output(
    record: GroundedAnswerRecord,
    reconciled_citations: List[ReconciledCitation],
    rerank_enabled: bool = False,
    inspect_evidence: bool = True
) -> str:
    """Formats the demonstration output in clean, readable terminal sections."""
    lines: List[str] = []
    width = 82

    # A. Header
    lines.append("=" * width)
    lines.append("SCHOLARRAG — EVALUATED HYBRID RAG OVER ML RESEARCH PAPERS")
    lines.append(
        "Architecture: Dense (BGE-Small) + Sparse (BM25) -> Reciprocal Rank Fusion (k=60)"
    )
    rerank_str = "Enabled (ms-marco-MiniLM-L-6-v2)" if rerank_enabled else "Disabled (Direct RRF)"
    lines.append(f"Reranking:    {rerank_str}")
    lines.append("Generator:    Qwen 2.5 3B (Ollama) | Vector DB: Qdrant Local")
    lines.append("=" * width)
    lines.append("")

    # B. Query
    lines.append("[USER QUERY]")
    lines.append(f"  {record.question}")
    lines.append("")

    # C. Retrieval Summary
    lines.append("[RETRIEVAL SUMMARY]")
    budget = record.context_budget
    lines.append(f"  Candidate Chunks Retrieved:  {budget.total_candidate_chunks}")
    lines.append(f"  Included in Context Budget:  {budget.included_chunks_count} chunks")
    if budget.omitted_chunks_count > 0:
        lines.append(f"  Omitted Due to Token Limit:  {budget.omitted_chunks_count} chunks")
    lines.append(f"  Estimated Context Tokens:    {budget.estimated_context_tokens} / {budget.max_context_tokens} max")
    lines.append(f"  Retrieval Latency:           {record.retrieval_latency:.3f} s")
    if rerank_enabled:
        lines.append(f"  Cross-Encoder Rerank Latency:{record.rerank_latency:.3f} s")
    lines.append("")

    # D. Generated Answer & Abstention
    lines.append("[GENERATED ANSWER]")
    if record.abstained:
        lines.append(f"  {record.answer}")
        lines.append("")
        lines.append("  >>> ABSTENTION NOTICE: Model determined evidence was insufficient.")
        lines.append(f"      Refusal token: {record.refusal_reason or INSUFFICIENT_EVIDENCE_REFUSAL}")
    else:
        # Wrap answer nicely
        for paragraph in record.answer.split("\n"):
            lines.append(f"  {paragraph}")
    lines.append("")

    # E. Citation Validation & Display Reconciliation
    lines.append("[CITATION AUDIT & RECONCILIATION]")
    if record.abstained:
        lines.append("  Query abstained: No citations evaluated or expected.")
    else:
        summary = record.citation_summary
        exact_count = sum(1 for rc in reconciled_citations if rc.status == "VALID_ALIGNED")
        swap_count = sum(1 for rc in reconciled_citations if rc.status == "RECONCILED_SWAP")
        mismatch_count = sum(1 for rc in reconciled_citations if rc.status in ("CHUNK_MISMATCH", "UNRESOLVED"))

        lines.append(f"  Total Emitted Citations:     {summary.total_citations}")
        lines.append(f"  Exact Level 1 Valid Matches: {exact_count}")
        lines.append(f"  Reconciled Index Swaps:      {swap_count}")
        lines.append(f"  Unresolved / Mismatched:     {mismatch_count}")
        lines.append(f"  Lexical Relevance Rate:      {summary.level2_lexical_relevance_rate:.1%}")
        lines.append("")

        if reconciled_citations:
            lines.append("  Reconciliation Mapping:")
            lines.append("  " + "-" * 78)
            for idx, rc in enumerate(reconciled_citations, 1):
                lines.append(f"  [{idx}] Raw Citation:   {rc.raw_citation}")
                lines.append(f"      Status:         {rc.status}")
                lines.append(f"      Display Tag:    {rc.reconciled_tag}")
                lines.append(f"      Audit Note:     {rc.explanation}")
            lines.append("  " + "-" * 78)
    lines.append("")

    # F. Evidence Inspection
    if inspect_evidence and record.retrieved_chunks:
        lines.append("[EVIDENCE INSPECTION — RETRIEVED CONTEXT PASSAGES]")
        for i, chunk in enumerate(record.retrieved_chunks, 1):
            lines.append(f"  [Doc {i}] ID: {chunk.chunk_id}")
            lines.append(f"         Paper:   {chunk.title} (arXiv:{chunk.arxiv_id})")
            lines.append(f"         Section: {chunk.section} (Pages {chunk.page_start}-{chunk.page_end})")
            lines.append(f"         Score:   {chunk.similarity_score:.4f}")
            clean_text = chunk.text.replace("\r", " ").replace("\n", " ").strip()
            preview = (clean_text[:180] + "...") if len(clean_text) > 180 else clean_text
            lines.append(f"         Excerpt: \"{preview}\"")
            lines.append("")

    # G. Execution Timers
    lines.append("[EXECUTION TIMERS]")
    lines.append(f"  Retrieval:  {record.retrieval_latency:.3f} s")
    if rerank_enabled:
        lines.append(f"  Reranking:  {record.rerank_latency:.3f} s")
    lines.append(f"  Generation: {record.generation_latency:.3f} s")
    lines.append(f"  Total:      {record.total_latency:.3f} s")
    lines.append("=" * width)

    return "\n".join(lines)


def run_query(
    question: str,
    top_k: int = 10,
    rerank: bool = False,
    max_tokens: int = 3200,
    inspect_evidence: bool = True
) -> Tuple[GroundedAnswerRecord, List[ReconciledCitation], str]:
    """
    Executes grounded RAG pipeline and returns record, reconciled citations, and formatted report.
    """
    reranker = CrossEncoderReranker() if rerank else None
    generator = GroundedAnswerGenerator(
        reranker=reranker,
        top_k=top_k,
        max_context_tokens=max_tokens,
        enable_reranker=rerank
    )

    record = generator.answer_question(question=question, top_k=top_k, rerank=rerank)
    reconciled = reconcile_citations(
        citations=record.citation_summary.citations,
        context_chunks=record.retrieved_chunks
    )
    report = format_demo_output(
        record=record,
        reconciled_citations=reconciled,
        rerank_enabled=rerank,
        inspect_evidence=inspect_evidence
    )
    return record, reconciled, report


def main():
    parser = argparse.ArgumentParser(
        description="ScholarRAG - Evaluated Hybrid RAG Query & Demonstration CLI"
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        required=True,
        help="Research question to answer from the indexed ML papers"
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=10,
        help="Number of retrieved chunks (default: 10)"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        default=False,
        help="Enable Cross-Encoder reranking (default: False)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=3200,
        help="Maximum prompt context budget in tokens (default: 3200)"
    )
    parser.add_argument(
        "--no-evidence",
        action="store_true",
        default=False,
        help="Omit detailed evidence passage inspection"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print raw JSON record instead of formatted report"
    )

    args = parser.parse_args()
    question = args.question.strip()

    record, reconciled, report = run_query(
        question=question,
        top_k=args.top_k,
        rerank=args.rerank,
        max_tokens=args.max_tokens,
        inspect_evidence=not args.no_evidence
    )

    if args.json:
        print(record.model_dump_json(indent=2))
    else:
        print(report)


if __name__ == "__main__":
    main()
