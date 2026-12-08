"""Reusable UI components for the ScholarRAG Streamlit interface."""
import html
from typing import Any, Dict, List, Optional
import streamlit as st

from generation.grounded_answer_generator import GroundedAnswerRecord, INSUFFICIENT_EVIDENCE_REFUSAL
from scripts.query import ReconciledCitation
from retrieval.dense_retriever import RetrievedChunk


def render_header(ollama_status: Dict[str, Any], qdrant_status: Dict[str, Any]):
    """Renders the top branded banner with live service health indicator pills."""
    ol_class = "status-online" if (ollama_status.get("available") and ollama_status.get("model_available")) else "status-offline"
    ol_dot = "status-dot-green" if (ollama_status.get("available") and ollama_status.get("model_available")) else "status-dot-red"
    ol_text = ollama_status.get("message", "Ollama status unknown")

    qd_class = "status-online" if qdrant_status.get("available") else "status-offline"
    qd_dot = "status-dot-green" if qdrant_status.get("available") else "status-dot-red"
    qd_text = qdrant_status.get("message", "Qdrant status unknown")

    st.markdown(
        f"""
        <div class="app-header">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px;">
                <div>
                    <h1 class="app-title">
                        <span>🔬 ScholarRAG</span>
                    </h1>
                    <p class="app-subtitle">
                        Evaluated Hybrid Retrieval-Augmented Generation over ML Research Papers<br/>
                        <span style="font-size: 12px; color: #64748b;">
                            Dense (BGE-Small) + Sparse (BM25) • Reciprocal Rank Fusion (k=60) • Local Qwen 2.5 3B (Ollama)
                        </span>
                    </p>
                </div>
                <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 6px;">
                    <div class="status-pill {ol_class}">
                        <span class="status-dot {ol_dot}"></span> {html.escape(ol_text)}
                    </div>
                    <div class="status-pill {qd_class}">
                        <span class="status-dot {qd_dot}"></span> {html.escape(qd_text)}
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_pipeline_bar(rerank_enabled: bool):
    """Renders the pipeline flowchart bar."""
    rerank_style = "color: #a5b4fc; border-color: #6366f1;" if rerank_enabled else "color: #64748b; border-color: #334155;"
    rerank_label = "Cross-Encoder (Active)" if rerank_enabled else "Reranking (Bypassed)"

    st.markdown(
        f"""
        <div class="pipeline-bar">
            <span style="font-weight: 700; color: #94a3b8; text-transform: uppercase; font-size: 11px; margin-right: 4px;">RAG Pipeline</span>
            <span class="pipeline-step">Query</span>
            <span class="pipeline-arrow">➔</span>
            <span class="pipeline-step">BGE Dense + BM25</span>
            <span class="pipeline-arrow">➔</span>
            <span class="pipeline-step">RRF Fusion (k=60)</span>
            <span class="pipeline-arrow">➔</span>
            <span class="pipeline-step" style="{rerank_style}">{rerank_label}</span>
            <span class="pipeline-arrow">➔</span>
            <span class="pipeline-step">Context Budget (3.2k)</span>
            <span class="pipeline-arrow">➔</span>
            <span class="pipeline-step">Qwen 2.5 3B</span>
            <span class="pipeline-arrow">➔</span>
            <span class="pipeline-step" style="border-color: #10b981; color: #6ee7b7;">Grounded Answer</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_kpi_bar(record: GroundedAnswerRecord, rerank_enabled: bool):
    """Renders top-level execution metrics."""
    budget = record.context_budget
    summary = record.citation_summary

    if record.abstained:
        val_status = "Abstained (100% Refusal)"
        val_sub = "Canonical refusal preserved"
    elif summary.total_citations > 0:
        val_status = f"{summary.citation_precision:.1%}"
        val_sub = f"{summary.valid_citations_count}/{summary.total_citations} Level 1 valid"
    else:
        val_status = "0 Citations"
        val_sub = "No citations emitted"

    tokens_sub = f"{budget.included_chunks_count} chunks in context"

    st.markdown(
        f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <div class="kpi-title">Retrieval Latency</div>
                <div class="kpi-value">{record.retrieval_latency:.3f}s</div>
                <div class="kpi-subtitle">Dense + BM25 RRF</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Generation Latency</div>
                <div class="kpi-value">{record.generation_latency:.2f}s</div>
                <div class="kpi-subtitle">Qwen 2.5 3B (CPU)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Total Latency</div>
                <div class="kpi-value">{record.total_latency:.2f}s</div>
                <div class="kpi-subtitle">End-to-end response</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Context Budget</div>
                <div class="kpi-value">{budget.estimated_context_tokens} <span style="font-size: 14px; font-weight: normal; color: #64748b;">/ {budget.max_context_tokens}</span></div>
                <div class="kpi-subtitle">{tokens_sub}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Citation Precision</div>
                <div class="kpi-value">{val_status}</div>
                <div class="kpi-subtitle">{val_sub}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_answer_section(record: GroundedAnswerRecord, reconciled_citations: List[ReconciledCitation]):
    """Renders the generated answer and citation reconciliation audit."""
    if record.abstained:
        st.markdown(
            f"""
            <div class="abstention-box">
                <div style="font-weight: 700; font-size: 14px; margin-bottom: 6px; display: flex; align-items: center; gap: 8px;">
                    <span>⚠️ ABSTENTION TRIGGERED: INSUFFICIENT EVIDENCE</span>
                </div>
                <div style="font-size: 14px; line-height: 1.5;">
                    The model determined that the retrieved corpus passages do not contain sufficient empirical evidence to substantiate a factual answer.
                </div>
                <div style="margin-top: 10px; font-family: monospace; font-size: 12px; background: rgba(0,0,0,0.3); padding: 4px 8px; border-radius: 4px; display: inline-block;">
                    Emitted Token: {html.escape(record.answer)}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    # Normal answer display
    paragraphs = [p.strip() for p in record.answer.split("\n") if p.strip()]
    formatted_body = "".join(f"<p style='margin-bottom: 12px;'>{html.escape(p)}</p>" for p in paragraphs)

    st.markdown(
        f"""
        <div class="answer-box">
            <div class="answer-header">
                <span>📝 Evidence-Grounded Response</span>
                <span style="font-size: 11px; color: #94a3b8; font-weight: normal;">Qwen 2.5 3B</span>
            </div>
            {formatted_body}
        </div>
        """,
        unsafe_allow_html=True
    )

    # Citation Audit Table
    st.markdown("#### 🔍 Citation Verification & Reconciliation Audit")
    summary = record.citation_summary

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Citations", summary.total_citations)
    with c2:
        st.metric("Level 1 Valid (Exact)", sum(1 for rc in reconciled_citations if rc.status == "VALID_ALIGNED"))
    with c3:
        st.metric("Reconciled Swaps", sum(1 for rc in reconciled_citations if rc.status == "RECONCILED_SWAP"))
    with c4:
        st.metric("Level 2 Lexical Overlap", f"{summary.level2_lexical_relevance_rate:.1%}")

    if reconciled_citations:
        table_rows = []
        for i, rc in enumerate(reconciled_citations, 1):
            status_color = "#10b981" if rc.status == "VALID_ALIGNED" else ("#f59e0b" if rc.status == "RECONCILED_SWAP" else "#ef4444")
            table_rows.append({
                "#": i,
                "Raw Model Citation": rc.raw_citation,
                "Context Target": f"Doc {rc.actual_doc_index}" if rc.actual_doc_index else "Not Found",
                "Status": rc.status,
                "Audit Clarification": rc.explanation
            })
        st.table(table_rows)

    st.caption(
        "**Verification Levels**: Level 1 validates syntax, index bounds, and context chunk ID alignment. "
        "Level 2 calculates token Jaccard lexical overlap between the cited claim and passage text. "
        "Level 3 semantic entailment remains an active research direction and is marked as *not evaluated*."
    )


def render_evidence_explorer(record: GroundedAnswerRecord, show_previews: bool = True):
    """Renders expandable evidence cards for each retrieved context document."""
    st.markdown("#### 📚 Retrieved Context Passages (Evidence Explorer)")

    if not record.retrieved_chunks:
        st.info("No context chunks were retrieved.")
        return

    for i, chunk in enumerate(record.retrieved_chunks, 1):
        score_type = "RRF Fusion Score"
        with st.expander(f"[Doc {i}] {chunk.title} — {chunk.section} (Score: {chunk.similarity_score:.4f})", expanded=(i <= 2 and show_previews)):
            st.markdown(
                f"""
                <div class="evidence-card">
                    <div class="evidence-header">
                        <div>
                            <span class="doc-badge">Doc {i}</span>
                            <span style="font-weight: 600; color: #f8fafc; margin-left: 8px;">{html.escape(chunk.title)}</span>
                        </div>
                        <div>
                            <span class="score-badge">{score_type}: {chunk.similarity_score:.4f}</span>
                        </div>
                    </div>
                    <div style="font-size: 12px; color: #94a3b8; margin-bottom: 6px;">
                        <strong>arXiv:</strong> <a href="https://arxiv.org/abs/{chunk.arxiv_id}" target="_blank" style="color: #818cf8; text-decoration: none;">{chunk.arxiv_id}</a> • 
                        <strong>Section:</strong> {html.escape(chunk.section)} • 
                        <strong>Pages:</strong> {chunk.page_start}–{chunk.page_end}
                    </div>
                    <div>
                        <span style="font-size: 11px; color: #64748b;">Canonical Chunk ID:</span> 
                        <span class="chunk-id-tag">{html.escape(chunk.chunk_id)}</span>
                    </div>
                    <div class="evidence-text">
                        "{html.escape(chunk.text.strip())}"
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


def render_retrieval_inspector(record: GroundedAnswerRecord, rerank_enabled: bool, top_k: int):
    """Renders technical retrieval inspection metrics."""
    st.markdown("#### ⚙️ Retrieval Inspector & Context Budget")
    budget = record.context_budget

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("**Search Pool Sizing**")
        st.markdown(f"- Dense Candidates Target: `{top_k}`")
        st.markdown(f"- BM25 Candidates Target: `{top_k}`")
        st.markdown(f"- Total Candidate Chunks: `{budget.total_candidate_chunks}`")
    with r2:
        st.markdown("**Fusion & Reranking**")
        st.markdown("- Fusion Method: `Reciprocal Rank Fusion (k=60)`")
        rerank_str = "Enabled (`ms-marco-MiniLM-L-6-v2`)" if rerank_enabled else "Disabled (Direct RRF)"
        st.markdown(f"- Reranker Status: `{rerank_str}`")
        st.markdown(f"- Rerank Latency: `{record.rerank_latency:.3f}s`" if rerank_enabled else "- Rerank Latency: `0.000s (bypassed)`")
    with r3:
        st.markdown("**Context Budgeting**")
        st.markdown(f"- Chunks Included: `{budget.included_chunks_count}`")
        st.markdown(f"- Chunks Omitted: `{budget.omitted_chunks_count}`")
        st.markdown(f"- Estimated Tokens: `{budget.estimated_context_tokens} / {budget.max_context_tokens}`")


def render_performance_panel(record: GroundedAnswerRecord, rerank_enabled: bool):
    """Renders comprehensive timing breakdown."""
    st.markdown("#### ⏱️ Latency & Performance Breakdown")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.metric("Retrieval Time", f"{record.retrieval_latency * 1000:.1f} ms")
    with p2:
        rerank_val = f"{record.rerank_latency * 1000:.1f} ms" if rerank_enabled else "N/A"
        st.metric("Reranking Time", rerank_val)
    with p3:
        st.metric("LLM Generation", f"{record.generation_latency:.2f} s")
    with p4:
        st.metric("Total End-to-End", f"{record.total_latency:.2f} s")

    st.info(
        "💡 **Interviewer Latency Note**: Hybrid RRF executes in sub-second time (~50–200ms). "
        "Generation latency reflects local Qwen 2.5 3B inference running on CPU (~5–12 tokens/sec). "
        "Unanswerable queries demonstrate instantaneous refusal termination (<1s)."
    )

