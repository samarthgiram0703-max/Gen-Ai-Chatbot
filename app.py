import os
import tempfile
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from rag_engine import RAGEngine

# ── Load Environment Variables ───────────────────────────────────────────────
load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chat with Customer Data",
    page_icon="🏠",
    layout="wide",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }

    .chat-user {
        background: #e8f4fd;
        border-left: 4px solid #2196F3;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }

    .chat-bot {
        background: #f3f7f3;
        border-left: 4px solid #4CAF50;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }

    .stButton button {
        width: 100%;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ── API Key Check ────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("""
⚠️ GEMINI_API_KEY not found.

Create a `.env` file in your project folder and add:

GEMINI_API_KEY=your_api_key_here
""")
    st.stop()

# ── Load Engine ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_engine(file_path: str):
    return RAGEngine(
        data_path=file_path,
        gemini_api_key=GEMINI_API_KEY
    )

# ── File Upload ──────────────────────────────────────────────────────────────
DEFAULT_FILE = "pune_real_estate_leads_updated.xlsx"

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload Excel File",
    type=["xlsx", "xls"],
    help="Upload your customer leads Excel file"
)

if uploaded_file:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
    tmp.write(uploaded_file.read())
    tmp.flush()
    data_path = tmp.name

    st.sidebar.success(f"✅ Loaded: {uploaded_file.name}")

elif os.path.exists(DEFAULT_FILE):
    data_path = DEFAULT_FILE
    st.sidebar.info(f"📄 Using default file: {DEFAULT_FILE}")

else:
    st.warning("⚠️ Please upload an Excel file to continue.")
    st.stop()

# ── Initialize Engine ────────────────────────────────────────────────────────
engine = load_engine(data_path)

# ── Session State ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏠 Chat with Customer Data</h1>
    <p>Ask questions about your customer Excel data in plain English</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:

    st.header("📊 Data Overview")

    try:
        stats = engine.get_stats()

        st.markdown(f"""
| Metric | Value |
|---|---|
| Total Leads | {stats['total']} |
| Avg Budget | ₹{stats['avg_budget']:,.0f} |
| Max Budget | ₹{stats['max_budget']:,.0f} |
| Min Budget | ₹{stats['min_budget']:,.0f} |
| Locations | {stats['locations']} |
| Property Types | {stats['property_types']} |
""")

    except Exception as e:
        st.error(f"Error loading stats: {e}")

    st.divider()

    st.header("💡 Sample Questions")

    sample_questions = [
        "How many customers have budget above 90 lakhs?",
        "List customers looking for 2BHK in Pune",
        "What is the average budget?",
        "Which location has the most leads?",
        "Who has the highest budget?",
        "How many customers are interested in 3BHK?",
        "Show customers with budget between 50 and 80 lakhs",
        "List customers expecting possession in 2026",
    ]

    for question in sample_questions:
        if st.button(question):
            st.session_state.pending_query = question

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ── Chat Section ─────────────────────────────────────────────────────────────
st.subheader("💬 Conversation")

for msg in st.session_state.messages:

    if msg["role"] == "user":
        st.markdown(
            f'<div class="chat-user">🙋 <b>You:</b> {msg["content"]}</div>',
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            f'<div class="chat-bot">🤖 <b>Assistant:</b><br>{msg["content"]}</div>',
            unsafe_allow_html=True
        )

# ── Handle Sidebar Question Click ───────────────────────────────────────────
if "pending_query" in st.session_state:

    query = st.session_state.pop("pending_query")

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.spinner("Analyzing data..."):
        try:
            answer = engine.query(query)
        except Exception as e:
            answer = f"Error: {str(e)}"

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()

# ── User Input ───────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask anything about the customer data...")

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.spinner("Thinking..."):

        try:
            answer = engine.query(user_input)

        except Exception as e:
            answer = f"Error: {str(e)}"

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()