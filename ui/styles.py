"""Custom CSS styling and dark theme definitions for ScholarRAG Streamlit UI."""

DARK_THEME_CSS = """
<style>
/* Global resets & background */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0b0f19 !important;
    color: #f8fafc !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

[data-testid="stHeader"] {
    background-color: rgba(11, 15, 25, 0.85) !important;
    backdrop-filter: blur(8px);
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #0e1526 !important;
    border-right: 1px solid #1e293b !important;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

/* Header branding */
.app-header {
    background: linear-gradient(135deg, #131b2e 0%, #162036 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 24px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
}

.app-title {
    font-size: 26px;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: -0.5px;
    margin: 0 0 6px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}

.app-subtitle {
    font-size: 14px;
    color: #94a3b8;
    margin: 0;
    line-height: 1.4;
}

/* Metric / KPI Cards */
.kpi-container {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 20px;
}

.kpi-card {
    background-color: #131b2e;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 14px 18px;
    flex: 1 1 180px;
    min-width: 140px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    transition: transform 0.15s ease, border-color 0.15s ease;
}

.kpi-card:hover {
    border-color: #6366f1;
    transform: translateY(-1px);
}

.kpi-title {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #94a3b8;
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 22px;
    font-weight: 700;
    color: #f8fafc;
}

.kpi-subtitle {
    font-size: 11px;
    color: #64748b;
    margin-top: 4px;
}

/* Pipeline Flow */
.pipeline-bar {
    display: flex;
    align-items: center;
    background-color: #131b2e;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 12px 18px;
    margin-bottom: 24px;
    gap: 10px;
    font-size: 12px;
    color: #cbd5e1;
    overflow-x: auto;
}

.pipeline-step {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    background-color: #162036;
    border: 1px solid #1e293b;
    border-radius: 6px;
    font-weight: 500;
    white-space: nowrap;
}

.pipeline-arrow {
    color: #6366f1;
    font-weight: bold;
}

/* Answer Card */
.answer-box {
    background-color: #131b2e;
    border: 1px solid #1e293b;
    border-left: 4px solid #6366f1;
    border-radius: 10px;
    padding: 22px 24px;
    margin-bottom: 24px;
    font-size: 15px;
    line-height: 1.65;
    color: #f1f5f9;
}

.answer-header {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #818cf8;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

/* Abstention Card */
.abstention-box {
    background-color: #1c1917;
    border: 1px solid #78350f;
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 24px;
    font-size: 14px;
    color: #fef3c7;
}

/* Evidence Cards */
.evidence-card {
    background-color: #131b2e;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
    transition: border-color 0.15s ease;
}

.evidence-card:hover {
    border-color: #3b82f6;
}

.evidence-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
    flex-wrap: wrap;
    gap: 8px;
}

.doc-badge {
    background-color: #1e1b4b;
    color: #a5b4fc;
    border: 1px solid #4338ca;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 700;
}

.score-badge {
    background-color: #064e3b;
    color: #6ee7b7;
    border: 1px solid #047857;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
}

.chunk-id-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: #94a3b8;
    background-color: #0b0f19;
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid #1e293b;
    user-select: all;
}

.evidence-text {
    font-size: 13.5px;
    line-height: 1.55;
    color: #cbd5e1;
    margin-top: 8px;
    border-left: 2px solid #334155;
    padding-left: 12px;
}

/* Status Indicators */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 6px;
}

.status-online {
    background-color: rgba(16, 185, 129, 0.12);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.status-offline {
    background-color: rgba(239, 68, 68, 0.12);
    color: #ef4444;
    border: 1px solid rgba(239, 68, 68, 0.3);
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}

.status-dot-green { background-color: #10b981; box-shadow: 0 0 6px #10b981; }
.status-dot-red { background-color: #ef4444; }

/* Streamlit button overrides */
div.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    color: #ffffff !important;
    border: 1px solid #818cf8 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 8px 24px !important;
    transition: all 0.15s ease !important;
}

div.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35) !important;
    border-color: #a5b4fc !important;
    transform: translateY(-1px) !important;
}

/* Text area & inputs */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
    background-color: #131b2e !important;
    border: 1px solid #1e293b !important;
    color: #f8fafc !important;
    border-radius: 8px !important;
}

[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 1px #6366f1 !important;
}

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background-color: #0e1526;
    border-bottom: 1px solid #1e293b;
    gap: 8px;
}

[data-testid="stTabs"] [data-baseweb="tab"] {
    color: #94a3b8 !important;
    border-radius: 6px 6px 0 0;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stTabs"] [aria-selected="true"] {
    color: #f8fafc !important;
    border-bottom: 2px solid #6366f1 !important;
}
</style>
"""


def inject_custom_styles():
    """Injects the custom CSS stylesheet into the Streamlit app view."""
    import streamlit as st
    st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)

