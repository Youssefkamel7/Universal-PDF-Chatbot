
import torch
import faiss
import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


print("RAG Engine imports completed successfully!")

# ==============================
# Model Configuration
# ==============================

MODEL_NAME = "mistralai/Mistral-Nemo-Instruct-2407"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ==============================
# Load Models
# ==============================

def load_models():

    print("Loading Mistral Nemo model...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    model.eval()

    print("Mistral Nemo loaded successfully!")

    print("Loading Embedding Model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Embedding Model loaded successfully!")

    return tokenizer, model, embedding_model

# ==============================
# Model Configuration
# ==============================

MODEL_NAME = "mistralai/Mistral-Nemo-Instruct-2407"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ==============================
# Load Models
# ==============================

def load_models():

    print("Loading Mistral Nemo model...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    model.eval()

    print("Mistral Nemo loaded successfully!")

    print("Loading Embedding Model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Embedding Model loaded successfully!")

    return tokenizer, model, embedding_model

# ==============================
# PDF Text Extraction
# ==============================

def extract_text_from_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            extracted_pages.append({
                "page": page_number,
                "text": text.strip()
            })

    print("PDF processed successfully!")
    print("Total pages:", len(reader.pages))
    print("Pages with text:", len(extracted_pages))

    return extracted_pages

# ==============================
# Text Chunking
# ==============================

def split_text_into_chunks(
    extracted_pages,
    chunk_size=500,
    chunk_overlap=100
):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = []

    for page_data in extracted_pages:

        page_chunks = text_splitter.split_text(
            page_data["text"]
        )

        for chunk in page_chunks:

            chunks.append({
                "text": chunk,
                "page": page_data["page"]
            })

    print("Text chunking completed successfully!")
    print("Total chunks:", len(chunks))

    return chunks

# ==============================
# Build FAISS Vector Store
# ==============================

def build_vector_store(chunks, embedding_model):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    vector_store = faiss.IndexFlatL2(dimension)

    vector_store.add(embeddings)

    print("Vector store built successfully!")
    print("Total vectors:", vector_store.ntotal)
    print("Vector dimension:", dimension)

    return vector_store

# ==============================
# Information Retrieval
# ==============================

def retrieve_dynamic(
    query,
    vector_store,
    chunks,
    embedding_model,
    top_k=5
):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    distances, indices = vector_store.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    retrieved_chunks = []

    for idx in indices[0]:

        if idx < 0:
            continue

        retrieved_chunks.append(chunks[idx])

    print(
        f"Retrieved {len(retrieved_chunks)} relevant chunks."
    )

    return retrieved_chunks

# ==============================
# Answer Generation
# ==============================

def generate_answer(
    query,
    retrieved_chunks,
    tokenizer,
    model
):

    context = "\n\n".join(
        [
            f"Page {chunk['page']}: {chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""<s>[INST]
You are a helpful AI assistant.
Answer the user's question using ONLY the provided context.

Do not use external knowledge or invent information.

If the answer is not found in the context, say:
"I couldn't find the answer in the uploaded documents."

Context:
{context}

Question:
{query}

Answer:
[/INST]"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return answer.strip()

# ==============================
# Quiz Generation
# ==============================

def generate_quiz(
    chunks,
    tokenizer,
    model,
    num_questions=10,
    difficulty="Medium",
    question_type="MCQ"
):

    if not chunks:
        return "No document content is available."

    # Select up to 12 evenly distributed chunks
    max_chunks = 12

    if len(chunks) > max_chunks:

        indices = np.linspace(
            0,
            len(chunks) - 1,
            max_chunks,
            dtype=int
        )

        selected_chunks = [
            chunks[i] for i in indices
        ]

    else:
        selected_chunks = chunks

    # Build context with page numbers
    context = "\n\n".join(
        [
            f"Page {chunk['page']}: {chunk['text']}"
            for chunk in selected_chunks
        ]
    )

    # Limit context length
    context = context[:12000]

    # Question type instructions
    if question_type == "MCQ":

        instructions = (
            "Create multiple-choice questions. "
            "Each question must have four options (A, B, C, D), "
            "the correct answer, and a short explanation."
        )

    elif question_type == "True/False":

        instructions = (
            "Create True or False questions. "
            "Include the correct answer and a short explanation."
        )

    else:

        instructions = (
            "Create essay questions with their model answers. "
            "Use only information explicitly stated in the context. "
            "Do not add external examples, facts, or regulations."
        )

    prompt = f"""<s>[INST]
You are an educational quiz generator.

Generate exactly {num_questions} questions.

Difficulty: {difficulty}
Question type: {question_type}

Instructions:
{instructions}

Important rules:
- Use ONLY the provided context.
- Do not use external knowledge.
- Do not invent facts or examples.
- Make sure every answer is supported by the context.
- Avoid repeating the same question.

Context:
{context}

Generate the quiz now.
[/INST]"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=min(
                3000,
                max(1200, num_questions * 250)
            ),
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[-1]

    quiz = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    )

    return quiz.strip()
