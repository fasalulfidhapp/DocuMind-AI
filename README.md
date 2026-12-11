# 📚 DocuMind AI – Intelligent Document Assistant

An AI-powered document assistant that uses **Retrieval-Augmented Generation (RAG)** to understand PDF documents and answer user questions using their contents.

DocuMind AI combines semantic search, vector similarity retrieval and Google's Gemini model to provide context-aware answers with source references.

## 🚀 Live Demo

**Live Application:** https://documind-ai-rkuh4qtsvykrpzybarchbj.streamlit.app/

**GitHub Repository:** https://github.com/fasalulfidhapp/DocuMind-AI

## ✨ Features

- **PDF Upload:** Upload PDF documents for intelligent analysis.
- **Text Extraction:** Extract text from PDF documents using PyPDF.
- **Text Chunking:** Split extracted content into smaller, manageable chunks.
- **Semantic Embeddings:** Generate text embeddings using Sentence Transformers.
- **Vector Search:** Retrieve relevant document chunks using FAISS.
- **AI Question Answering:** Generate context-aware answers using Google Gemini.
- **Source References:** Display relevant source pages and document content.
- **Document Summarization:** Generate summaries of uploaded documents.
- **Suggested Questions:** Generate relevant questions based on document content.
- **Chat History:** Maintain conversation history.
- **Report Export:** Download conversation reports in PDF and TXT formats.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Google Gemini | AI-powered answer generation |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector similarity search |
| LangChain | Text splitting |
| PyPDF | PDF text extraction |
| NumPy | Numerical operations |
| ReportLab | PDF report generation |
| Python-dotenv | Environment variable management |

## 🧠 System Architecture

DocuMind AI follows a Retrieval-Augmented Generation architecture.

### Document Processing Pipeline

1. User uploads a PDF document.
2. PyPDF extracts text from the document.
3. LangChain splits the extracted text into chunks.
4. Sentence Transformers converts chunks into vector embeddings.
5. FAISS stores and indexes the embeddings.

### Question Answering Pipeline

1. User enters a question.
2. The question is converted into an embedding.
3. FAISS retrieves the top 5 relevant document chunks.
4. Retrieved content is passed to Google Gemini.
5. Gemini generates an answer using the retrieved context.
6. The application displays the answer and source references.

## 🏗️ Architecture Diagram

```text
             USER
               |
               v
        Upload PDF Document
               |
               v
        PDF Text Extraction
               |
               v
          Text Chunking
               |
               v
      Sentence Transformer
          Embeddings
               |
               v
          FAISS Index
               |
               |
      USER ASKS QUESTION
               |
               v
       Question Embedding
               |
               v
       FAISS Similarity Search
               |
               v
       Retrieve Top-5 Chunks
               |
               v
       Google Gemini Model
               |
               v
       Context-Aware Answer
               |
               v
        Answer + Sources
```

## 📊 Model Evaluation

The retrieval and answer-generation performance was evaluated using a test set of 36 questions based on a Natural Disasters PDF document.

### Evaluation Results

| Metric | Result |
|---|---:|
| Number of Test Questions | 36 |
| Hit Rate | 86.11% |
| Recall@5 | 86.11% |
| Mean Reciprocal Rank (MRR) | 0.6940 |
| Average LLM-Judged Answer Score | 9.22/10 |

**Evaluation Notes:**

- Hit Rate measures how often at least one relevant result was retrieved.
- Recall@5 measures the retrieval of relevant information within the top 5 results.
- MRR measures the ranking position of the first relevant result.
- The answer score is generated using an LLM-based evaluation method and is not an independently verified accuracy measurement.

## 📁 Project Structure

```text
DocuMind_AI/
│
├── app.py
├── rag_pipeline.py
├── embeddings.py
├── evaluation.py
├── pdf_reader.py
├── text_chunking.py
├── vector_store.py
├── run_evaluation.py
├── search_test.py
├── test_gemini.py
├── test_questions.json
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/fasalulfidhapp/DocuMind-AI.git
```

### 2. Navigate to the project directory

```bash
cd DocuMind-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the Gemini API key

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your `.env` file or API key to GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the GitHub repository.

The Gemini API key is configured securely through Streamlit Cloud Secrets.

## 🎯 Project Objective

The objective of DocuMind AI is to make document interaction easier by allowing users to ask natural-language questions and receive answers grounded in the contents of their uploaded PDF documents.

Instead of manually searching through lengthy documents, users can retrieve relevant information through an AI-powered conversational interface.

## 🔮 Future Improvements

- Support multiple PDF documents.
- Improve retrieval performance and ranking.
- Add document comparison.
- Support additional document formats.
- Explore conversational memory and advanced RAG techniques.

## 👨‍💻 Developer

**Fasalul Fidha P P**

B.Tech – Artificial Intelligence and Data Science

GitHub: https://github.com/fasalulfidhapp

---

⭐ If you find this project interesting, consider giving the repository a star!