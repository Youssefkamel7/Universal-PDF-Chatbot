# 🚀 Universal PDF Chatbot | LLMs Training – November 2026

> 📚 This repository contains my project developed as part of the Large Language Models (LLMs) Training Program at Edrak for AI, starting in November 2026.

## 👤 Participant

| Field            | Value                                  |
| ---------------- | -------------------------------------- |
| Full Name        | Youssef Kamel                          |
| Project Name     | Universal PDF Chatbot                  |
| GitHub Username  | Youssefkamel7                          |
| Training Batch   | November 2026                          |
| Training Program | Large Language Models (LLMs) Program   |
| Organization     | Edrak for AI                            |

---

# 📖 Project Overview

Universal PDF Chatbot is an AI-powered application that allows users to interact with PDF documents using natural language.

The project uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded PDF files and generate answers based on their content.

Users can upload PDF documents, ask questions, and generate quizzes to test their understanding of the uploaded materials.

The application combines Large Language Models, semantic search, and vector databases to provide an interactive document question-answering experience.

---

# ✨ Features

* **PDF Upload and Processing:** Upload PDF documents and extract their text automatically.
* **AI-Powered Question Answering:** Ask questions and receive answers based on the uploaded document content.
* **Retrieval-Augmented Generation (RAG):** Retrieve relevant text chunks using semantic similarity before generating answers.
* **Quiz Generation:** Generate quizzes from document content.
* **Multiple Question Types:** Support MCQ, True/False, and Essay questions.
* **Customizable Quizzes:** Choose the number of questions and difficulty level.
* **Interactive Chat Interface:** Interact with uploaded documents through a Streamlit application.

---

# 🛠️ Technologies Used

* **Python** – Main programming language.
* **Kaggle Notebooks** – Development and execution environment.
* **Streamlit** – Interactive web application interface.
* **PyTorch** – Deep learning framework.
* **Hugging Face Transformers** – Language model integration.
* **Mistral Nemo Instruct 2407** – Large Language Model for answer and quiz generation.
* **Sentence Transformers** – Text embedding generation.
* **FAISS** – Vector similarity search and retrieval.
* **LangChain Text Splitters** – Document text chunking.
* **PyPDF** – PDF text extraction.
* **BitsAndBytes** – 4-bit model quantization.
* **NumPy** – Numerical operations.
* **ngrok** – Public access to the Streamlit application.

---

# ⚙️ Installation

The project is developed and executed using **Kaggle Notebooks**.

### 1. Open Kaggle Notebook

Create or open a Kaggle Notebook and configure the required GPU and Internet settings.

### 2. Install Dependencies

Install the project dependencies in the Kaggle environment:

```python
!pip install -r /kaggle/working/Universal-PDF-Chatbot/requirements.txt
```

### 3. Prepare Project Files

The project contains the following main files:

```text
Universal-PDF-Chatbot/
│
├── app.py
├── rag_engine.py
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── chat-interface.png
    └── quiz-generation.png
```

### 4. Load the Required Models

The application uses:

- Mistral Nemo Instruct 2407 for text generation.
- Sentence Transformers for generating embeddings.

The language model is loaded using 4-bit quantization to reduce GPU memory consumption.

### 5. Launch the Application

The Streamlit application is launched from the Kaggle Notebook using Python subprocess management.

The application is then exposed through an ngrok tunnel to generate a public access link.

---

# 🚀 Usage

1. Open and run the Kaggle Notebook.
2. Install the required dependencies.
3. Load the language model and embedding model.
4. Initialize the RAG components and prepare the application.
5. Launch the Streamlit application from the notebook.
6. Access the application using the generated public URL.
7. Upload one or more PDF documents.
8. Process the documents to extract text, split it into chunks, and build the FAISS vector store.
9. Ask questions about the uploaded documents through the chat interface.
10. Generate quizzes by selecting the number of questions, difficulty level, and question type.

---

# 📸 Demo

### Chat Interface

![Chat Interface](screenshots/Screenshot%202026-12-27%20223533.png)

### Quiz Generation

![Quiz Generation](screenshots/Screenshot%202026-12-27%20223559.png)

---

# 📈 Results

* Successfully developed a PDF question-answering application using Retrieval-Augmented Generation (RAG).
* Implemented PDF text extraction and document chunking.
* Generated text embeddings using Sentence Transformers.
* Built a FAISS vector store for semantic information retrieval.
* Integrated Mistral Nemo Instruct using 4-bit quantization.
* Implemented context-based answer generation.
* Developed quiz generation supporting MCQ, True/False, and Essay questions.
* Created an interactive Streamlit interface for document interaction.

---

# 🔮 Future Improvements

* Support additional document formats such as DOCX and PPTX.
* Improve retrieval accuracy using advanced embedding models and reranking techniques.
* Add conversation history and downloadable quiz reports.

---

# 📚 About the Training

This project was developed as part of the **Large Language Models (LLMs) Training Program**, which started in **November 2026**, at **Edrak for AI**.

The project demonstrates practical applications of Large Language Models, document processing, semantic search, and Retrieval-Augmented Generation (RAG).

For more information about the organization and its training programs, visit:

[**Edrak for AI**](https://edrak4ai.com/en)

---

# 📄 License

This project is shared for educational and portfolio purposes.
