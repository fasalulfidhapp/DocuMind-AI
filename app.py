
import streamlit as st
from sentence_transformers import SentenceTransformer

from io import BytesIO
from html import escape

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

from rag_pipeline import (
    process_pdf,
    ask_question,
    summarize_document,
    generate_suggested_questions
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #10131c;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #171b29;
}

.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #8b9cff;
}

.subtitle {
    color: #aab1c5;
    font-size: 16px;
}

.stButton button {
    border-radius: 10px;
    border: 1px solid #5365d8;
    background-color: #5365d8;
    color: white;
    width: 100%;
}

.stButton button:hover {
    background-color: #3949ab;
    color: white;
}

[data-testid="stChatMessage"] {
    background-color: #1a2030;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- EXPORT FUNCTIONS ----------------

def create_text_report(chat_history, file_name):

    report = f"DOCUMIND AI - CHAT REPORT\n"
    report += f"Document: {file_name}\n"
    report += "=" * 60 + "\n\n"

    for number, chat in enumerate(chat_history, start=1):

        report += f"QUESTION {number}\n"
        report += chat["question"] + "\n\n"

        report += "ANSWER\n"
        report += chat["answer"] + "\n\n"

        if chat["pages"]:

            pages = ", ".join(
                str(page) for page in chat["pages"]
            )

            report += "Source pages: " + pages + "\n\n"

        report += "-" * 60 + "\n\n"

    return report

def create_pdf_report(chat_history, file_name):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph("DocuMind AI - Chat Report", styles["Title"])
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Document: " + escape(file_name),
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    for number, chat in enumerate(chat_history, start=1):

        question = escape(chat["question"]).replace("\n", "<br/>")
        answer = escape(chat["answer"]).replace("\n", "<br/>")

        # Standard PDF fonts may not support all Unicode characters.
        question = question.encode("latin-1", "replace").decode("latin-1")
        answer = answer.encode("latin-1", "replace").decode("latin-1")

        story.append(
            Paragraph(
                f"<b>Question {number}</b>",
                styles["Heading2"]
            )
        )

        story.append(
            Paragraph(question, styles["BodyText"])
        )

        story.append(Spacer(1, 10))

        story.append(
            Paragraph("<b>Answer</b>", styles["Heading3"])
        )

        story.append(
            Paragraph(answer, styles["BodyText"])
        )

        story.append(Spacer(1, 10))

        if chat["pages"]:

            pages = ", ".join(
                str(page) for page in chat["pages"]
            )

            story.append(
                Paragraph(
                    f"<b>Source pages:</b> {pages}",
                    styles["Normal"]
                )
            )

        story.append(Spacer(1, 20))

    document.build(story)

    pdf_bytes = buffer.getvalue()

    buffer.close()

    return pdf_bytes

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embedding_model()

# ---------------- SESSION STATE ----------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "file_name" not in st.session_state:
    st.session_state.file_name = None

if "document_summary" not in st.session_state:
    st.session_state.document_summary = None

if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("📚 DocuMind AI")

    st.caption("Intelligent Document Assistant")

    st.divider()

    st.subheader("📂 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if uploaded_file is not None:

        if st.session_state.file_name != uploaded_file.name:

            with st.spinner("Processing your PDF..."):

                pdf_bytes = uploaded_file.getvalue()

                chunks, index = process_pdf(
                    pdf_bytes,
                    embedding_model
                )

                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.file_name = uploaded_file.name

                st.session_state.chat_history = []
                st.session_state.document_summary = None
                st.session_state.suggested_questions = []
                st.session_state.pending_question = None

        st.success("PDF processed successfully!")

        st.write("📄", uploaded_file.name)

        st.write(
            "Total text chunks:",
            len(st.session_state.chunks)
        )

    st.divider()

    if st.button("➕ New Chat"):

        st.session_state.chat_history = []
        st.session_state.pending_question = None
        st.rerun()

    if st.button("🗑️ Clear Chat History"):

        st.session_state.chat_history = []
        st.session_state.pending_question = None
        st.rerun()

# ---------------- MAIN PAGE ----------------

st.markdown(
    '<div class="main-title">DocuMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload your documents and get intelligent answers.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- DOCUMENT SUMMARIZATION ----------------

if st.session_state.file_name is not None:

    st.subheader("📝 Document Summarization")

    if st.button("Generate Document Summary"):

        with st.spinner("Generating document summary..."):

            try:

                summary = summarize_document(
                    st.session_state.chunks
                )

                st.session_state.document_summary = summary

            except Exception as e:

                st.error(f"Summary generation failed: {e}")

    if st.session_state.document_summary:

        with st.container(border=True):

            st.subheader("📖 Document Summary")

            st.markdown(
                st.session_state.document_summary
            )

st.divider()

# ---------------- SUGGESTED QUESTIONS ----------------

if st.session_state.file_name is not None:

    st.subheader("💡 Suggested Questions")

    if st.button("Generate Suggested Questions"):

        with st.spinner("Finding useful questions from your document..."):

            try:

                questions = generate_suggested_questions(
                    st.session_state.chunks
                )

                st.session_state.suggested_questions = questions

            except Exception as e:

                st.error(f"Question generation failed: {e}")

    for i, suggested_question in enumerate(
        st.session_state.suggested_questions
    ):

        if st.button(
            f"❓ {suggested_question}",
            key=f"suggested_{i}"
        ):

            st.session_state.pending_question = suggested_question
            st.rerun()

st.divider()

# ---------------- CHAT INTERFACE ----------------

if st.session_state.file_name is None:

    st.info("👈 Upload a PDF from the sidebar to get started.")

else:

    st.subheader("💬 Chat with your document")

    # Display previous messages
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):

            st.write(chat["question"])

        with st.chat_message("assistant"):

            st.write(chat["answer"])

            if chat["pages"]:

                pages = ", ".join(
                    str(page) for page in chat["pages"]
                )

                st.caption("📖 Source pages: " + pages)

            with st.expander("View relevant document text"):

                for chunk in chat["sources"]:

                    st.write("Page:", chunk["page"])
                    st.write(chunk["text"])
                    st.divider()

    # Question input
    typed_question = st.chat_input(
        "Ask anything about your document..."
    )

    question = typed_question or st.session_state.pending_question

    if question:

        st.session_state.pending_question = None

        with st.chat_message("user"):

            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner("DocuMind AI is thinking..."):

                answer, source_pages, source_chunks = ask_question(
                    question,
                    st.session_state.chunks,
                    st.session_state.index,
                    embedding_model
                )

            st.write(answer)

            if source_pages:

                pages = ", ".join(
                    str(page) for page in source_pages
                )

                st.caption("📖 Source pages: " + pages)

            with st.expander("View relevant document text"):

                for chunk in source_chunks:

                    st.write("Page:", chunk["page"])
                    st.write(chunk["text"])
                    st.divider()

        # Save conversation
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "pages": source_pages,
            "sources": source_chunks
        })

        st.rerun()

# ---------------- DOWNLOAD CHAT REPORT ----------------

if st.session_state.chat_history:

    st.divider()

    st.subheader("📥 Download Your Answers")

    st.write(
        "Download your conversation with answers "
        "and their source page references."
    )

    text_report = create_text_report(
        st.session_state.chat_history,
        st.session_state.file_name
    )

    pdf_report = create_pdf_report(
        st.session_state.chat_history,
        st.session_state.file_name
    )

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="📄 Download as PDF",
            data=pdf_report,
            file_name="DocuMind_AI_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    with col2:

        st.download_button(
            label="📝 Download as TXT",
            data=text_report,
            file_name="DocuMind_AI_Report.txt",
            mime="text/plain",
            use_container_width=True
        )