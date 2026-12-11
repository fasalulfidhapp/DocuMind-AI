
import os
import time
import faiss
import numpy as np

from io import BytesIO
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. LOAD GEMINI API KEY
# ==========================================


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

if not api_key:
    raise ValueError("GEMINI_API_KEY not found")


client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"


# ==========================================
# 2. PROCESS UPLOADED PDF
# ==========================================

def process_pdf(pdf_bytes, embedding_model):

    reader = PdfReader(BytesIO(pdf_bytes))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = []

    # Extract text page by page
    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""

        if page_text.strip():

            page_chunks = splitter.split_text(page_text)

            for chunk in page_chunks:

                chunks.append({
                    "text": chunk,
                    "page": page_number
                })

    if not chunks:
        raise ValueError("No readable text found in this PDF.")

    # Generate normalized embeddings
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True
    )

    embeddings = np.array(embeddings).astype("float32")

    # Create FAISS cosine similarity index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return chunks, index


# ==========================================
# 3. ANSWER QUESTIONS WITH IMPROVED RAG
# ==========================================

def ask_question(question, chunks, index, embedding_model):

    # Convert question into normalized embedding
    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    # Retrieve the five most relevant chunks
    scores, indices = index.search(
        question_embedding,
        min(5, index.ntotal)
    )

    context = ""

    source_pages = set()

    source_chunks = []

    # Minimum cosine similarity threshold
    similarity_threshold = 0.25

    # Select relevant chunks
    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        # Ignore chunks with low relevance
        if score < similarity_threshold:
            continue

        chunk = chunks[idx]

        context += (
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

        source_pages.add(chunk["page"])

        source_chunks.append(chunk)

    # Check whether relevant information was found
    if not source_chunks:

        return (
            "The answer is not available in the uploaded document.",
            [],
            []
        )

    # Prepare improved Gemini prompt
    prompt = f"""
    You are DocuMind AI, an intelligent document assistant.

    Answer the user's question using ONLY the provided
    document context.

    Instructions:

    1. Use only information found in the context.
    2. Do not invent facts or assume missing information.
    3. If the context does not contain enough information,
       clearly say that the answer is not available
       in the uploaded document.
    4. Give clear and accurate explanations.
    5. Use simple English.
    6. Organize long answers using headings and bullet points.
    7. Do not confuse information from different topics.

    Document Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    # Generate answer with automatic retry
    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            return (
                response.text,
                sorted(source_pages),
                source_chunks
            )

        except ServerError:

            if attempt < 2:

                time.sleep(2 * (attempt + 1))

            else:

                error_message = (
                    "Gemini is temporarily busy. "
                    "Please try asking your question again."
                )

                return (
                    error_message,
                    sorted(source_pages),
                    source_chunks
                )


# ==========================================
# 4. AUTOMATIC DOCUMENT SUMMARIZATION
# ==========================================

def summarize_document(chunks):

    # Divide document chunks into smaller groups
    batch_size = 25

    partial_summaries = []

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        document_text = ""

        for chunk in batch:

            document_text += (
                f"\nPage {chunk['page']}:\n"
                f"{chunk['text']}\n"
            )

        prompt = f"""
        You are DocuMind AI, an intelligent document assistant.

        Summarize the following document content.

        Include:
        1. Main topic
        2. Important concepts
        3. Key points
        4. Important definitions or facts

        Use simple and clear English.
        Use headings and bullet points.
        Do not add information that is not in the document.

        Document content:
        {document_text}

        Summary:
        """

        # Generate section summary with automatic retry
        for attempt in range(3):

            try:

                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt
                )

                partial_summaries.append(response.text)
                break

            except ServerError:

                if attempt < 2:

                    time.sleep(2 * (attempt + 1))

                else:

                    raise RuntimeError(
                        "Gemini is temporarily busy. "
                        "Please try again in a few moments."
                    )

    # Combine all section summaries
    combined_text = "\n\n".join(partial_summaries)

    final_prompt = f"""
    You are DocuMind AI.

    Create one complete and well-organized summary
    of this document using the section summaries below.

    Include:
    1. Document overview
    2. Important topics
    3. Key concepts and definitions
    4. Important points to remember

    Use simple English, headings and bullet points.
    Do not introduce information that is not present
    in the section summaries.

    Section summaries:
    {combined_text}

    Final document summary:
    """

    # Generate final summary with automatic retry
    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=final_prompt
            )

            return response.text

        except ServerError:

            if attempt < 2:

                time.sleep(2 * (attempt + 1))

            else:

                raise RuntimeError(
                    "Gemini is temporarily busy. "
                    "Please try again in a few moments."
                )


# ==========================================
# 5. GENERATE SUGGESTED QUESTIONS
# ==========================================

def generate_suggested_questions(chunks):

    # Select document content
    document_text = ""

    for chunk in chunks[:30]:

        document_text += (
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    prompt = f"""
    You are DocuMind AI.

    Read the following document content and generate
    5 useful questions that a student can ask about it.

    Requirements:
    1. Questions must be based only on the document.
    2. Cover different important topics.
    3. Include conceptual and explanatory questions.
    4. Keep the questions short and clear.
    5. Do not provide answers.

    Return ONLY the 5 questions.
    Put each question on a separate line.
    Do not include numbering or additional explanations.

    Document:
    {document_text}

    Suggested questions:
    """

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            questions = [
                line.strip().lstrip("0123456789.-) ").strip()
                for line in response.text.splitlines()
                if line.strip()
            ]

            return questions[:5]

        except ServerError:

            if attempt < 2:

                time.sleep(2 * (attempt + 1))

            else:

                raise RuntimeError(
                    "Gemini is temporarily busy. "
                    "Please try again."
                )
