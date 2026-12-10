"""ScholarRAG — Streamlit Research Assistant Frontend (Phase 7B).

Interactive interface for evaluated Hybrid RAG over ML research papers,
featuring grounded generation, inline citation audit, evidence inspection,
and deterministic display-layer citation reconciliation.
"""
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import streamlit as st

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generation.grounded_answer_generator import GroundedAnswerGenerator
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from scripts.query import reconcile_citations

from ui.styles import inject_custom_styles
from ui.health import check_ollama_status, check_qdrant_status
from ui.components import (
    render_header,
    render_pipeline_bar,
    render_kpi_bar,
    render_answer_section,
    render_evidence_explorer,
    render_retrieval_inspector,
    render_performance_panel,
)

# Benchmark question presets loaded from frozen evaluation dataset
BENCHMARK_EXAMPLES = {
    "Select an authentic benchmark question...": "",
    "F001: LoRA Parameter Efficiency (Single-Hop Factual)": "What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer for large neural networks?",
    "M004: C2-Routing High-Res VQA (Multi-Chunk Synthesis)": "What computational problem does high-resolution VQA create for vision-language models, and what dual approach does C2-Routing use to reduce inference FLOPs?",
    "U001: FlashAttention-3 SRAM Tiling (Unanswerable Control)": "What SRAM tiling optimizations does FlashAttention-3 implement to maximize tensor core utilization on Hopper GPUs?",
    "F002: Speculative Decoding (Citation Index-Swap Audit)": "How does speculative decoding accelerate LLM inference during generation?",
}


@st.cache_resource(show_spinner=False)
def get_cached_generator(top_k: int, max_tokens: int, enable_rerank: bool) -> GroundedAnswerGenerator:
    """Initializes and caches the GroundedAnswerGenerator to prevent reloading models on every interaction."""
    reranker = CrossEncoderReranker() if enable_rerank else None
    return GroundedAnswerGenerator(
        reranker=reranker,
        top_k=top_k,
        max_context_tokens=max_tokens,
        enable_reranker=enable_rerank
    )


def initialize_session_state():
    """Initializes persistent session state variables."""
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_query" not in st.session_state:
        st.session_state["last_query"] = ""


def on_example_change():
    """Callback when a preset example question is chosen from the sidebar."""
    selected_key = st.session_state.get("example_selector", "")
    chosen_question = BENCHMARK_EXAMPLES.get(selected_key, "")
    if chosen_question:
        st.session_state["query_input"] = chosen_question


def _render_sidebar(
    ollama_status: Dict[str, Any],
    qdrant_status: Dict[str, Any],
) -> Tuple[int, bool, int, bool]:
    """Renders sidebar configuration controls, example selector, and service health."""
    with st.sidebar:
        st.markdown("### ⚙️ Retrieval Configuration")

        top_k = st.slider(
            "Retrieved Passages (Top-K)",
            min_value=3,
            max_value=20,
            value=10,
            step=1,
            help="Number of candidate chunks retrieved via Dense + BM25 RRF fusion."
        )

        enable_rerank = st.toggle(
            "Cross-Encoder Reranker",
            value=False,
            help="Apply joint query-passage cross-attention (ms-marco-MiniLM-L-6-v2). Note: +2,450ms CPU overhead."
        )

        max_context_tokens = st.slider(
            "Context Token Budget",
            min_value=1200,
            max_value=4800,
            value=3200,
            step=200,
            help="Maximum context token budget passed to Qwen 2.5 3B generator."
        )

        show_previews = st.checkbox(
            "Expand Top Evidence Cards",
            value=True,
            help="Automatically expand the top retrieved evidence cards in the explorer."
        )

        st.markdown("---")
        st.markdown("### 🧪 Benchmark Example Queries")
        st.caption("Select a frozen question from the 75-question benchmark to populate the input:")

        st.selectbox(
            "Choose Example",
            options=list(BENCHMARK_EXAMPLES.keys()),
            key="example_selector",
            on_change=on_example_change,
            label_visibility="collapsed"
        )

        st.markdown("---")
        st.markdown("### 🔌 System Services")

        ol_color = "🟢" if (ollama_status.get("available") and ollama_status.get("model_available")) else "🔴"
        st.markdown(f"**Ollama Local API:** {ol_color} `{ollama_status.get('message')}`")

        qd_color = "🟢" if qdrant_status.get("available") else "🔴"
        st.markdown(f"**Qdrant Vector DB:** {qd_color} `{qdrant_status.get('message')}`")

        st.markdown("---")
        st.caption("ScholarRAG v1.0 • Evaluated on 30 ML papers (1,924 chunks)")

    return top_k, enable_rerank, max_context_tokens, show_previews


def _handle_query_submission(
    user_question: str,
    top_k: int,
    max_context_tokens: int,
    enable_rerank: bool,
    ollama_status: Dict[str, Any],
    qdrant_status: Dict[str, Any],
) -> None:
    """Validates service readiness and executes the RAG query when submitted."""
    clean_q = user_question.strip()
    if not clean_q:
        st.warning("Please enter a research question before submitting.")
        return
    if not ollama_status.get("available"):
        st.error(
            "❌ **Ollama Service Unavailable**: Cannot generate answers because the local Ollama server is offline. "
            "Please run `ollama serve` in a terminal and ensure `qwen2.5:3b` is installed."
        )
        return
    if not qdrant_status.get("available"):
        st.error(
            f"❌ **Vector Store Unavailable**: {qdrant_status.get('message')}. "
            "Ensure `storage/qdrant/` is populated with the 30 indexed papers."
        )
        return

    with st.spinner("🔍 Executing Hybrid RRF retrieval and generating grounded answer with Qwen 2.5 3B..."):
        try:
            generator = get_cached_generator(
                top_k=top_k,
                max_tokens=max_context_tokens,
                enable_rerank=enable_rerank
            )
            record = generator.answer_question(
                question=clean_q,
                top_k=top_k,
                rerank=enable_rerank
            )
            reconciled = reconcile_citations(
                citations=record.citation_summary.citations,
                context_chunks=record.retrieved_chunks
            )
            st.session_state["last_result"] = (record, reconciled, enable_rerank, top_k)
            st.session_state["last_query"] = clean_q
        except Exception as e:
            st.error(f"Execution Error: {str(e)}")


def _render_results_tabs(show_previews: bool) -> None:
    """Renders KPI metrics and tabbed results when a query result exists in session state."""
    last_result = st.session_state.get("last_result")
    if last_result is None:
        return

    record, reconciled, was_reranked, query_top_k = last_result
    st.markdown("---")
    render_kpi_bar(record, was_reranked)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Answer & Citations",
        "📚 Evidence Explorer",
        "⚙️ Retrieval Inspector",
        "⏱️ Performance Breakdown"
    ])

    with tab1:
        render_answer_section(record, reconciled)
    with tab2:
        render_evidence_explorer(record, show_previews=show_previews)
    with tab3:
        render_retrieval_inspector(record, was_reranked, top_k=query_top_k)
    with tab4:
        render_performance_panel(record, was_reranked)


def main():
    st.set_page_config(
        page_title="ScholarRAG — Hybrid RAG Research Assistant",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    inject_custom_styles()
    initialize_session_state()

    ollama_status = check_ollama_status()
    qdrant_status = check_qdrant_status()

    top_k, enable_rerank, max_context_tokens, show_previews = _render_sidebar(
        ollama_status, qdrant_status
    )

    render_header(ollama_status, qdrant_status)
    render_pipeline_bar(enable_rerank)

    st.markdown("### 💬 Ask a Research Question")
    user_question = st.text_area(
        "Enter research question:",
        value=st.session_state["query_input"],
        placeholder="Type a research question over the 30 indexed ML papers (e.g., 'What is LoRA parameter efficiency?')...",
        height=95,
        label_visibility="collapsed"
    )

    col_btn1, col_btn2, _ = st.columns([1.5, 1.5, 6])
    with col_btn1:
        submit_btn = st.button("🚀 Ask ScholarRAG", use_container_width=True)
    with col_btn2:
        clear_btn = st.button("🗑️ Clear", use_container_width=True)

    if clear_btn:
        st.session_state["query_input"] = ""
        st.session_state["last_result"] = None
        st.session_state["last_query"] = ""
        st.rerun()

    if submit_btn:
        _handle_query_submission(
            user_question, top_k, max_context_tokens, enable_rerank, ollama_status, qdrant_status
        )

    _render_results_tabs(show_previews)


if __name__ == "__main__":
    main()

