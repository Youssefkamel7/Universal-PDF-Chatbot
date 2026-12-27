
import streamlit as st
import os
import torch
import gc

import rag_engine


# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Universal PDF Chatbot",
    page_icon="📚",
    layout="wide"
)


# ==============================
# Application Title
# ==============================

st.title("📚 Universal PDF Chatbot")

st.caption(
    "Chat with your documents and generate quizzes using AI."
)


# ==============================
# Session State
# ==============================

if "models_loaded" not in st.session_state:
    st.session_state.models_loaded = False

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==============================
# Model Loading
# ==============================

@st.cache_resource
def load_models():

    return rag_engine.load_models()


# ==============================
# Sidebar
# ==============================

with st.sidebar:

    st.header("⚙️ Settings")

    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "🚀 Process Documents",
        use_container_width=True
    )

    st.divider()

    st.subheader("Quiz Settings")

    num_questions = st.slider(
        "Number of Questions",
        min_value=1,
        max_value=20,
        value=5
    )

    difficulty = st.selectbox(
        "Difficulty",
        ["Easy", "Medium", "Hard"]
    )

    question_type = st.selectbox(
        "Question Type",
        ["MCQ", "True/False", "Essay"]
    )

# ==============================
# Document Processing
# ==============================

if process_button:

    if not uploaded_files:

        st.warning("Please upload at least one PDF file.")

    else:

        with st.spinner("Loading AI models..."):

            tokenizer, model, embedding_model = load_models()

        all_chunks = []

        for uploaded_file in uploaded_files:

            with st.spinner(f"Processing {uploaded_file.name}..."):

                temp_path = os.path.join(
                    "/kaggle/working",
                    uploaded_file.name
                )

                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                pages = rag_engine.extract_text_from_pdf(
                    temp_path
                )

                file_chunks = rag_engine.split_text_into_chunks(
                    pages
                )

                all_chunks.extend(file_chunks)

                os.remove(temp_path)

        if all_chunks:

            with st.spinner("Building FAISS Vector Store..."):

                vector_store = rag_engine.build_vector_store(
                    all_chunks,
                    embedding_model
                )

            st.session_state.tokenizer = tokenizer
            st.session_state.model = model
            st.session_state.embedding_model = embedding_model

            st.session_state.vector_store = vector_store
            st.session_state.chunks = all_chunks
            st.session_state.messages = []

            st.success("All documents processed successfully!")

            st.info(
                f"Total chunks: {len(all_chunks)}"
            )

        else:

            st.error("No readable text found in the uploaded PDFs.")

# ==============================
# Chat Interface
# ==============================

st.divider()

st.header("💬 Chat with your PDFs")

# Display Previous Messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User Question
if prompt := st.chat_input("Ask a question about your documents..."):

    if st.session_state.vector_store is None:

        st.warning("Please upload and process PDF documents first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Searching documents and generating answer..."):

                retrieved_chunks = rag_engine.retrieve_dynamic(
                    prompt,
                    st.session_state.vector_store,
                    st.session_state.chunks,
                    st.session_state.embedding_model,
                    top_k=5
                )

                answer = rag_engine.generate_answer(
                    prompt,
                    retrieved_chunks,
                    st.session_state.tokenizer,
                    st.session_state.model
                )

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

# ==============================
# Quiz Generation
# ==============================

st.divider()

st.header("📝 Generate Quiz")

if st.button("Generate Quiz", use_container_width=True):

    if st.session_state.vector_store is None:

        st.warning("Please upload and process PDF documents first.")

    else:

        with st.spinner("Generating your quiz..."):

            quiz = rag_engine.generate_quiz(
                st.session_state.chunks,
                st.session_state.tokenizer,
                st.session_state.model,
                num_questions=num_questions,
                difficulty=difficulty,
                question_type=question_type
            )

        st.markdown(quiz)
