
import streamlit as st
from backend.rag_pipeline import RAGPipeline


# ---------------------------------
# Application configuration
# ---------------------------------

st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 HR Policy Assistant")
st.subheader("Your Intelligent HR Knowledge Assistant")

st.write(
    "Upload HR policy documents and ask questions. "
    "Receive AI-generated answers grounded in your documents."
)


# ---------------------------------
# Groq API configuration
# ---------------------------------

try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    st.error("Groq API key is not configured in Streamlit Secrets.")
    st.stop()


# ---------------------------------
# Initialize RAG pipeline
# ---------------------------------

if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline(api_key)

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = set()

pipeline = st.session_state.rag_pipeline


# ---------------------------------
# Sidebar
# ---------------------------------

st.sidebar.title("Navigation")
st.sidebar.info("HR Policy Assistant | RAG v1.2")

st.sidebar.metric(
    "Indexed document chunks",
    pipeline.vector_store.count()
)

if st.sidebar.button("Clear all indexed documents"):
    pipeline.clear_documents()
    st.session_state.indexed_files = set()
    st.rerun()


# ---------------------------------
# Document upload
# ---------------------------------

st.header("📄 Upload HR Policy Documents")

uploaded_files = st.file_uploader(
    "Select PDF, DOCX or TXT documents",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

if st.button("Process and Index Documents"):

    if not uploaded_files:
        st.warning("Please upload at least one document.")

    else:
        for uploaded_file in uploaded_files:

            if uploaded_file.name in st.session_state.indexed_files:
                st.info(
                    f"{uploaded_file.name} is already indexed."
                )
                continue

            try:
                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):
                    chunk_count = pipeline.add_document(
                        uploaded_file
                    )

                st.session_state.indexed_files.add(
                    uploaded_file.name
                )

                st.success(
                    f"{uploaded_file.name}: "
                    f"{chunk_count} chunks indexed."
                )

            except Exception as error:
                st.error(
                    f"Could not process {uploaded_file.name}: {error}"
                )


# ---------------------------------
# Question and answer interface
# ---------------------------------

st.divider()

st.header("💬 Ask Your HR Question")

question = st.text_input(
    "Enter your question:",
    placeholder="Example: What is the annual leave policy?"
)

if st.button("Get Answer"):

    if not question.strip():
        st.warning("Please enter a question.")

    elif pipeline.vector_store.count() == 0:
        st.warning(
            "Please upload and index HR policy documents first."
        )

    else:
        try:
            with st.spinner(
                "Searching policies and generating answer..."
            ):

                result = pipeline.ask_question(question)

            st.subheader("AI Answer")
            st.write(result["answer"])

            # ---------------------------------
            # Retrieved Sources with Page Details
            # ---------------------------------

            st.subheader("Retrieved Sources")

            if result["sources"]:

                for number, source in enumerate(
                    result["sources"], start=1
                ):
                    st.markdown(
                        f"**Source {number}: {source['document']}**"
                    )

                    st.write(source["text"])

                    page = source.get(
                        "page",
                        "Not available"
                    )

                    st.caption(f"PDF Page: {page}")

                    st.caption(
                        f"Similarity score: {source.get('score', 'Not available')}"
                    )

                    if number < len(result["sources"]):
                        st.divider()

            else:
                st.info(
                    "No relevant sources were retrieved."
                )

        except Exception as error:
            st.error(f"An error occurred: {error}")


# ---------------------------------
# Footer
# ---------------------------------

st.divider()

st.caption(
    "Powered by Python, Streamlit, Groq, "
    "Sentence Transformers and FAISS."
)
