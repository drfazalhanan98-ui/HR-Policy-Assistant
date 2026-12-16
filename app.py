
import streamlit as st

# Application configuration
st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="📚",
    layout="wide"
)

# Application title
st.title("📚 HR Policy Assistant")

st.subheader("Your Intelligent HR Knowledge Assistant")

st.write(
    "Ask questions about organizational HR policies "
    "and receive document-based answers."
)

# Sidebar
st.sidebar.title("Navigation")
st.sidebar.info("RAG Application - Version 1.0")

# Document upload
st.header("📄 Upload HR Policy Documents")

uploaded_files = st.file_uploader(
    "Upload PDF, DOCX or TXT documents",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} document(s) uploaded.")

# Chat interface
st.header("💬 Ask Your HR Question")

question = st.text_input(
    "Enter your question:"
)

if st.button("Submit Question"):
    if question:
        st.info(
            "RAG engine is under development. "
            "Document retrieval and AI responses "
            "will be activated in the next development stages."
        )
    else:
        st.warning("Please enter a question.")

st.divider()

st.caption("Powered by Python, Streamlit, Groq API and RAG")
