
import json
import time
import re
from pathlib import Path
from statistics import mean

from sentence_transformers import SentenceTransformer
from google.genai.errors import ClientError, ServerError

from rag_pipeline import process_pdf, ask_question

from evaluation import (
    evaluate_retrieval,
    evaluate_answer,
    export_evaluation_csv
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).parent

PDF_PATH = BASE_DIR / "data" / "module2.pdf"
TEST_PATH = BASE_DIR / "test_questions.json"

OUTPUT_DIR = BASE_DIR / "evaluation_reports"
OUTPUT_PATH = OUTPUT_DIR / "rag_evaluation.csv"


# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

if not PDF_PATH.exists():
    raise FileNotFoundError(
        f"PDF file not found: {PDF_PATH}"
    )

if not TEST_PATH.exists():
    raise FileNotFoundError(
        f"Test questions file not found: {TEST_PATH}"
    )


# ==========================================
# 3. LOAD TEST QUESTIONS
# ==========================================

with open(TEST_PATH, "r", encoding="utf-8") as file:
    test_questions = json.load(file)

if not test_questions:
    raise ValueError("No test questions found.")

print("\nTotal test questions:", len(test_questions))


# ==========================================
# 4. RETRY HANDLER FOR GEMINI API
# ==========================================

def call_with_retry(function, *args, max_retries=5, **kwargs):

    for attempt in range(max_retries):

        try:
            return function(*args, **kwargs)

        except ClientError as error:

            error_message = str(error)

            # Handle Gemini rate limit (429)
            if (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            ):

                match = re.search(
                    r"retry in ([\d.]+)s",
                    error_message,
                    re.IGNORECASE
                )

                if match:
                    wait_time = float(match.group(1)) + 3
                else:
                    wait_time = 35

                print(
                    f"\nGemini rate limit reached."
                    f"\nWaiting {wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise

        except ServerError:

            wait_time = 5 * (attempt + 1)

            print(
                f"\nTemporary Gemini server error."
                f"\nRetrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

    raise RuntimeError(
        "Gemini API failed after maximum retry attempts."
    )


# ==========================================
# 5. LOAD EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 6. PROCESS PDF
# ==========================================

print("\nProcessing PDF...")

with open(PDF_PATH, "rb") as file:
    pdf_bytes = file.read()

chunks, index = process_pdf(
    pdf_bytes,
    embedding_model
)

print("Total chunks:", len(chunks))


# ==========================================
# 7. RETRIEVAL EVALUATION
# ==========================================

print("\nStarting retrieval evaluation...")

results, metrics = evaluate_retrieval(
    test_questions,
    chunks,
    index,
    embedding_model,
    k=5
)


# ==========================================
# 8. ANSWER QUALITY EVALUATION
# ==========================================

answer_scores = []

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for i, (result, test) in enumerate(
    zip(results, test_questions),
    start=1
):

    question = test["question"]
    expected_answer = test["expected_answer"]

    print("\n" + "=" * 60)
    print(f"QUESTION {i}: {question}")
    print("=" * 60)

    # --------------------------------------
    # Generate answer with retry handling
    # --------------------------------------

    print("\nGenerating answer...")

    generated_answer, source_pages, source_chunks = call_with_retry(
        ask_question,
        question,
        chunks,
        index,
        embedding_model
    )

    # Delay before the next Gemini request
    time.sleep(5)

    print("\nGenerated Answer:")
    print(generated_answer)

    # --------------------------------------
    # Evaluate generated answer
    # --------------------------------------

    print("\nEvaluating answer...")

    answer_evaluation = call_with_retry(
        evaluate_answer,
        question,
        expected_answer,
        generated_answer,
        source_chunks
    )

    # --------------------------------------
    # Store evaluation results
    # --------------------------------------

    result["generated_answer"] = generated_answer

    result["answer_evaluation"] = answer_evaluation

    answer_scores.append(
        answer_evaluation["overall_score"]
    )

    print("\nAnswer Evaluation:")

    print(
        "Correctness:",
        answer_evaluation["correctness"]
    )

    print(
        "Relevance:",
        answer_evaluation["relevance"]
    )

    print(
        "Completeness:",
        answer_evaluation["completeness"]
    )

    print(
        "Faithfulness:",
        answer_evaluation["faithfulness"]
    )

    print(
        "Overall Score:",
        answer_evaluation["overall_score"]
    )

    print(
        "Explanation:",
        answer_evaluation["explanation"]
    )

    # --------------------------------------
    # Save progress after each question
    # --------------------------------------

    export_evaluation_csv(
        results[:i],
        OUTPUT_PATH
    )

    print(
        f"\nProgress saved: {i}/{len(test_questions)} questions"
    )

    # Delay before the next question
    time.sleep(5)


# ==========================================
# 9. RETRIEVAL RESULTS
# ==========================================

print("\n" + "=" * 60)
print("RETRIEVAL EVALUATION RESULTS")
print("=" * 60)

print(
    f"Hit Rate: {metrics['hit_rate'] * 100:.2f}%"
)

print(
    f"Recall@5: {metrics['recall_at_k'] * 100:.2f}%"
)

print(
    f"Mean Reciprocal Rank (MRR): {metrics['mrr']:.4f}"
)


# ==========================================
# 10. ANSWER QUALITY RESULTS
# ==========================================

if answer_scores:

    average_score = mean(answer_scores)

    print("\n" + "=" * 60)
    print("ANSWER QUALITY RESULTS")
    print("=" * 60)

    print(
        f"Average Answer Score: {average_score:.2f}/10"
    )


# ==========================================
# 11. FINAL REPORT
# ==========================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETED!")
print("=" * 60)

print("\nTotal evaluated questions:", len(answer_scores))

print("Report location:", OUTPUT_PATH)
