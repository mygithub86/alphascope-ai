"""Streamlit dashboard for AlphaScope AI."""

import requests
import streamlit as st
from datetime import date, timedelta

# Configuration
API_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="AlphaScope AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for institutional look
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 600;
        color: #1a1a1a;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .citation-box {
        background-color: #f8f9fa;
        border-left: 3px solid #0066cc;
        padding: 1rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .source-tag {
        background-color: #e7f0ff;
        color: #0066cc;
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-size: 0.8rem;
        margin-right: 0.5rem;
    }
    .grounding-badge {
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .grounded {
        background-color: #d4edda;
        color: #155724;
    }
    .not-grounded {
        background-color: #f8d7da;
        color: #721c24;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .stTextInput > div > div > input {
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


def check_api_health():
    """Check if the API is available."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def search_documents(query: str, filters: dict) -> dict | None:
    """Send search request to API."""
    try:
        payload = {"query": query, **filters}
        response = requests.post(f"{API_URL}/api/v1/search", json=payload, timeout=60)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Search failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"API error: {str(e)}")
        return None


def get_documents() -> list:
    """Get list of indexed documents."""
    try:
        response = requests.get(f"{API_URL}/api/v1/documents", timeout=10)
        if response.status_code == 200:
            return response.json().get("documents", [])
        return []
    except Exception:
        return []


def upload_document(file) -> dict | None:
    """Upload a document to be indexed."""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        response = requests.post(f"{API_URL}/api/v1/ingest", files=files, timeout=120)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Upload failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"Upload error: {str(e)}")
        return None


# Header
st.markdown('<p class="main-header">🔬 AlphaScope AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Institutional-grade search with 100% grounded responses</p>', unsafe_allow_html=True)

# Check API status
api_healthy = check_api_health()
if not api_healthy:
    st.warning("⚠️ API server is not available. Start the server with: `uvicorn src.api.main:app --reload`")

# Sidebar - Filters
with st.sidebar:
    st.header("🔍 Search Filters")

    # Ticker filter
    ticker = st.text_input(
        "Ticker Symbol",
        placeholder="e.g., AAPL, MSFT",
        help="Filter results by stock ticker"
    )

    # Asset class filter
    asset_class = st.selectbox(
        "Asset Class",
        options=[None, "Equity", "Fixed Income", "Commodities", "FX", "Derivatives", "Real Estate", "Alternatives"],
        format_func=lambda x: "All Asset Classes" if x is None else x
    )

    # Date range filter
    st.subheader("Publication Date")
    col1, col2 = st.columns(2)
    with col1:
        date_from = st.date_input(
            "From",
            value=None,
            min_value=date(2014, 1, 1),
            max_value=date.today()
        )
    with col2:
        date_to = st.date_input(
            "To",
            value=None,
            min_value=date(2014, 1, 1),
            max_value=date.today()
        )

    # Number of results
    top_k = st.slider("Max Results", min_value=1, max_value=20, value=10)

    st.divider()

    # Document upload
    st.header("📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload Research Document",
        type=["pdf", "md"],
        help="Upload PDF or Markdown files"
    )

    if uploaded_file and st.button("Index Document", type="primary"):
        with st.spinner("Processing document..."):
            result = upload_document(uploaded_file)
            if result:
                st.success(f"✅ Indexed {result['chunks_created']} chunks")
                st.json(result.get("metadata", {}))

    st.divider()

    # Indexed documents
    st.header("📚 Indexed Documents")
    documents = get_documents()
    if documents:
        for doc in documents:
            with st.expander(doc["filename"]):
                st.write(f"**Ticker:** {doc.get('ticker', 'N/A')}")
                st.write(f"**Asset Class:** {doc.get('asset_class', 'N/A')}")
                st.write(f"**Pages:** {doc.get('total_pages', 0)}")
                st.write(f"**Chunks:** {doc.get('chunk_count', 0)}")
    else:
        st.info("No documents indexed yet")

# Main content - Search
st.header("Ask a Question")

# Search input
query = st.text_input(
    "Enter your research question",
    placeholder="e.g., What is Apple's revenue growth outlook for 2024?",
    label_visibility="collapsed"
)

# Build filters
filters = {}
if ticker:
    filters["ticker"] = ticker.upper()
if asset_class:
    filters["asset_class"] = asset_class
if date_from:
    filters["date_from"] = date_from.isoformat()
if date_to:
    filters["date_to"] = date_to.isoformat()
filters["top_k"] = top_k

# Search button
if st.button("🔍 Search", type="primary", disabled=not api_healthy) or (query and api_healthy):
    if query:
        with st.spinner("Searching and validating response..."):
            result = search_documents(query, filters)

            if result:
                # Metrics row
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Sources Found", result["total_sources"])

                with col2:
                    score_pct = f"{result['faithfulness_score'] * 100:.0f}%"
                    st.metric("Faithfulness", score_pct)

                with col3:
                    grounded_text = "✅ Grounded" if result["is_grounded"] else "⚠️ Ungrounded"
                    st.metric("Status", grounded_text)

                with col4:
                    time_str = f"{result['processing_time_ms']:.0f}ms"
                    st.metric("Response Time", time_str)

                st.divider()

                # Answer section
                st.subheader("📝 Answer")

                if result["is_grounded"]:
                    st.markdown(f"""
                    <div style="background-color: #f0f7ff; padding: 1.5rem; border-radius: 8px; border: 1px solid #cce0ff;">
                        {result['answer']}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning(result["answer"])

                # Citations section
                if result["citations"]:
                    st.subheader("📚 Citations")

                    for i, citation in enumerate(result["citations"], 1):
                        page_info = f"Page {citation['page_number']}" if citation.get("page_number") else ""
                        confidence = f"{citation['confidence'] * 100:.0f}%" if citation.get("confidence") else "N/A"

                        st.markdown(f"""
                        <div class="citation-box">
                            <span class="source-tag">[{i}]</span>
                            <strong>{citation['source_filename']}</strong> {page_info}
                            <span style="float: right; color: #666;">Confidence: {confidence}</span>
                        </div>
                        """, unsafe_allow_html=True)
    else:
        st.info("Enter a question to search the research database")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.85rem;">
    AlphaScope AI | Built with LangGraph, Pinecone, and FastAPI<br>
    All responses are validated for faithfulness to source documents
</div>
""", unsafe_allow_html=True)
