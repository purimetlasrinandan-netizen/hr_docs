import os
import streamlit as st
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Zyro Dynamics HR Help Desk",
    page_icon="🤖",
    layout="centered"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stChatMessage { border-radius: 12px; margin-bottom: 8px; }
    .stChatInputContainer { border-top: 2px solid #e0e0e0; padding-top: 10px; }
    .header-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        padding: 20px 30px;
        border-radius: 16px;
        margin-bottom: 20px;
        color: white;
    }
    .header-box h1 { color: white; font-size: 1.8rem; margin: 0; }
    .header-box p  { color: #aab4be; margin: 6px 0 0 0; font-size: 0.95rem; }
    .status-badge {
        display: inline-block;
        background: #22c55e;
        color: white;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 8px;
    }
    .source-chip {
        display: inline-block;
        background: #e8f4fd;
        color: #1565c0;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        margin: 2px;
        border: 1px solid #bbdefb;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h1>🤖 Zyro Dynamics HR Help Desk</h1>
    <p>Ask me anything about HR policies — leave, WFH, POSH, compensation, onboarding & more.</p>
    <span class="status-badge">● Online</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD API KEY
# ─────────────────────────────────────────────
# For Streamlit Cloud: add GROQ_API_KEY in secrets
# For local VS Code: create a .env file with GROQ_API_KEY=your_key
try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    from dotenv import load_dotenv
    load_dotenv()
    groq_api_key = os.environ.get("GROQ_API_KEY", "")

if not groq_api_key:
    st.error("❌ GROQ_API_KEY not found. Add it to `.env` file or Streamlit secrets.")
    st.stop()

os.environ["GROQ_API_KEY"] = groq_api_key

# ─────────────────────────────────────────────
# CORPUS PATH — folder containing your 11 PDF files
# ─────────────────────────────────────────────
CORPUS_PATH = "./hr_docs/"   # <-- Put all 11 PDFs inside this folder

# ─────────────────────────────────────────────
# BUILD RAG PIPELINE (cached so it runs only once)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="📚 Loading HR policy documents...")
def build_pipeline():
    # 1. Load PDFs
    loader = PyPDFDirectoryLoader(CORPUS_PATH)
    docs = loader.load()

    if len(docs) == 0:
        st.error(f"❌ No PDFs found in `{CORPUS_PATH}`. Please add the 11 HR PDF files there.")
        st.stop()

    # 2. Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)

    # 3. Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Vector store with MMR retriever
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20}
    )

    # 5. LLM
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1, max_tokens=512)

    return retriever, llm, len(docs), len(chunks)

retriever, llm, doc_count, chunk_count = build_pipeline()

# ─────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_template("""
You are an HR assistant for Zyro Dynamics Pvt. Ltd.
Answer the employee's question using ONLY the context provided below.
Be concise, clear, and factual. Use bullet points if listing multiple items.
If the answer is not clearly in the context, say "I don't have enough information on that in the policy documents."

Context:
{context}

Question: {question}

Answer:""")

OOS_PROMPT = ChatPromptTemplate.from_template("""
Classify if the following question is related to HR topics such as:
leave policy, salary, work from home, code of conduct, POSH, onboarding, 
performance review, compensation, IT policy, travel reimbursement, company policy.

Reply ONLY with "in_scope" or "out_of_scope". No other text.

Question: {question}""")

REFUSAL = (
    "I can only answer HR-related questions from Zyro Dynamics policy documents. "
    "This question appears to be outside my scope. "
    "Please contact HR directly at hr@zyro-dynamics.com for further assistance."
)

# ─────────────────────────────────────────────
# ASK FUNCTION
# ─────────────────────────────────────────────
def ask(question: str):
    # Guardrail check
    cls = llm.invoke(OOS_PROMPT.format(question=question)).content.strip().lower()
    if "out_of_scope" in cls:
        return REFUSAL, []

    # Retrieve
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    # Generate
    answer = llm.invoke(RAG_PROMPT.format(context=context, question=question)).content

    # Source filenames
    sources = list({
        os.path.basename(d.metadata.get("source", ""))
        for d in docs
        if d.metadata.get("source")
    })

    return answer, sources

# ─────────────────────────────────────────────
# SIDEBAR INFO
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📋 About")
    st.markdown(f"""
    **Model:** LLaMA 3.1 8B (Groq)  
    **Documents loaded:** {doc_count}  
    **Chunks indexed:** {chunk_count}  
    **Retrieval:** MMR (Top-5)
    """)
    st.divider()
    st.markdown("### 💡 Sample Questions")
    samples = [
        "How many casual leaves per year?",
        "What is the WFH policy?",
        "How to file a POSH complaint?",
        "What is the notice period?",
        "How is performance rating decided?",
        "What are travel reimbursement rules?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["prefill"] = s

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ─────────────────────────────────────────────
# CHAT INTERFACE
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Welcome message
    st.session_state.messages.append({
        "role": "assistant",
        "content": "👋 Hello! I'm the Zyro Dynamics HR assistant. Ask me anything about company policies — leave, WFH, compensation, POSH, and more!",
        "sources": []
    })

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            source_html = "".join(
                f'<span class="source-chip">📄 {s}</span>'
                for s in msg["sources"]
            )
            st.markdown(f'<div style="margin-top:6px">{source_html}</div>', unsafe_allow_html=True)

# Handle prefill from sidebar buttons
prefill = st.session_state.pop("prefill", None)

# Chat input
user_input = st.chat_input("Ask an HR question...") or prefill

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input, "sources": []})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching policy documents..."):
            answer, sources = ask(user_input)

        st.markdown(answer)

        if sources:
            source_html = "".join(
                f'<span class="source-chip">📄 {s}</span>'
                for s in sources
            )
            st.markdown(f'<div style="margin-top:6px">{source_html}</div>', unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
