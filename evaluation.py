
import csv
import json
import os
import time
import numpy as np

from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError


# ==========================================
# 1. LOAD GEMINI API KEY
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file")

evaluation_client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"


# ==========================================
# 2. RETRIEVE TOP-K DOCUMENT CHUNKS
# ==========================================

def retrieve_top_k(
    question,
    chunks,
    index,
    embedding_model,
    k=5
):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    scores, indices = index.search(
        question_embedding,
        min(k, index.ntotal)
    )

    retrieved_chunks = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        retrieved_chunks.append({

            "text": chunks[idx]["text"],

            "page": chunks[idx]["page"],

            "score": float(score)

        })

    return retrieved_chunks


# ==========================================
# 3. CALCULATE HIT RATE
# ==========================================

def calculate_hit_rate(results):

    if not results:
        return 0.0

    successful = sum(
        1 for result in results
        if result["relevant_found"]
    )

    return successful / len(results)


# ==========================================
# 4. CALCULATE RECALL@K
# ==========================================

def calculate_recall_at_k(results):

    if not results:
        return 0.0

    recalls = []

    for result in results:

        relevant_pages = set(
            result["relevant_pages"]
        )

        retrieved_pages = set(
            result["retrieved_pages"]
        )

        if not relevant_pages:
            continue

        recall = (
            len(
                relevant_pages.intersection(
                    retrieved_pages
                )
            )
            / len(relevant_pages)
        )

        recalls.append(recall)

    if not recalls:
        return 0.0

    return float(np.mean(recalls))


# ==========================================
# 5. CALCULATE MEAN RECIPROCAL RANK
# ==========================================

def calculate_mrr(results):

    if not results:
        return 0.0

    reciprocal_ranks = []

    for result in results:

        relevant_pages = set(
            result["relevant_pages"]
        )

        rank = 0

        for position, page in enumerate(
            result["retrieved_pages"],
            start=1
        ):

            if page in relevant_pages:

                rank = position

                break

        if rank > 0:

            reciprocal_ranks.append(1 / rank)

        else:

            reciprocal_ranks.append(0)

    return float(np.mean(reciprocal_ranks))


# ==========================================
# 6. RUN RETRIEVAL EVALUATION
# ==========================================

def evaluate_retrieval(
    test_questions,
    chunks,
    index,
    embedding_model,
    k=5
):

    results = []

    for test in test_questions:

        question = test["question"]

        relevant_pages = test["relevant_pages"]

        retrieved = retrieve_top_k(
            question,
            chunks,
            index,
            embedding_model,
            k
        )

        retrieved_pages = [
            chunk["page"]
            for chunk in retrieved
        ]

        relevant_found = any(
            page in relevant_pages
            for page in retrieved_pages
        )

        results.append({

            "question": question,

            "relevant_pages": relevant_pages,

            "retrieved_pages": retrieved_pages,

            "relevant_found": relevant_found,

            "retrieved_chunks": retrieved

        })

    metrics = {

        "hit_rate": calculate_hit_rate(results),

        "recall_at_k": calculate_recall_at_k(results),

        "mrr": calculate_mrr(results)

    }

    return results, metrics


# ==========================================
# 7. EVALUATE GENERATED ANSWER USING GEMINI
# ==========================================

def evaluate_answer(
    question,
    expected_answer,
    generated_answer,
    retrieved_chunks
):

    # Combine retrieved document context
    context = ""

    for chunk in retrieved_chunks:

        context += (
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    prompt = f"""
    You are an expert evaluator for a
    Retrieval-Augmented Generation application.

    Evaluate the generated answer using the question,
    reference answer, and retrieved document context.

    QUESTION:
    {question}

    REFERENCE ANSWER:
    {expected_answer}

    GENERATED ANSWER:
    {generated_answer}

    RETRIEVED DOCUMENT CONTEXT:
    {context}

    Evaluate the answer using these criteria:

    1. Correctness:
       Is the answer factually correct compared
       with the reference answer?

    2. Relevance:
       Does the answer directly address the question?

    3. Completeness:
       Does it cover the important points?

    4. Faithfulness:
       Are the claims supported by the retrieved context?

    Give each criterion a score from 0 to 10.

    Calculate the overall score as the average
    of the four criterion scores.

    Return ONLY valid JSON in this format:

    {{
        "correctness": 0,
        "relevance": 0,
        "completeness": 0,
        "faithfulness": 0,
        "overall_score": 0,
        "explanation": "Short explanation"
    }}

    Do not include Markdown or additional text.
    """

    # Generate evaluation with automatic retry
    for attempt in range(3):

        try:

            response = evaluation_client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if not response.text:

                raise ValueError(
                    "Empty response received from Gemini."
                )

            response_text = response.text.strip()

            # Remove Markdown code fences if present
            if response_text.startswith("```"):

                response_text = (
                    response_text
                    .replace("```json", "")
                    .replace("```", "")
                    .strip()
                )

            evaluation = json.loads(response_text)

            score_fields = [
                "correctness",
                "relevance",
                "completeness",
                "faithfulness",
                "overall_score"
            ]

            # Validate evaluation scores
            for field in score_fields:

                score = evaluation[field]

                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not 0 <= score <= 10
                ):

                    raise ValueError(
                        f"Invalid evaluation score: {field}"
                    )

            if not isinstance(
                evaluation["explanation"], str
            ):

                raise ValueError(
                    "Invalid evaluation explanation."
                )

            return evaluation

        except ServerError:

            if attempt < 2:

                time.sleep(2 * (attempt + 1))

            else:

                raise RuntimeError(
                    "Gemini is temporarily busy. "
                    "Please try again later."
                )

        except (
            json.JSONDecodeError,
            KeyError,
            ValueError
        ):

            if attempt < 2:

                time.sleep(1)

            else:

                raise RuntimeError(
                    "Gemini returned an invalid evaluation. "
                    "Please run the evaluation again."
                )


# ==========================================
# 8. EXPORT COMPLETE EVALUATION TO CSV
# ==========================================

def export_evaluation_csv(
    results,
    output_path
):

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        # CSV headings
        writer.writerow([

            "Question",

            "Expected Pages",

            "Retrieved Pages",

            "Similarity Scores",

            "Relevant Information Found",

            "Generated Answer",

            "Correctness",

            "Relevance",

            "Completeness",

            "Faithfulness",

            "Overall Score",

            "Evaluation Explanation"

        ])

        # Export individual evaluation results
        for result in results:

            similarity_scores = [

                round(chunk["score"], 4)

                for chunk in result["retrieved_chunks"]

            ]

            answer_eval = result.get(
                "answer_evaluation", {}
            )

            writer.writerow([

                result["question"],

                ", ".join(
                    map(str, result["relevant_pages"])
                ),

                ", ".join(
                    map(str, result["retrieved_pages"])
                ),

                ", ".join(
                    map(str, similarity_scores)
                ),

                (
                    "Yes"
                    if result["relevant_found"]
                    else "No"
                ),

                result.get("generated_answer", ""),

                answer_eval.get("correctness", ""),

                answer_eval.get("relevance", ""),

                answer_eval.get("completeness", ""),

                answer_eval.get("faithfulness", ""),

                answer_eval.get("overall_score", ""),

                answer_eval.get("explanation", "")

            ])

    print(
        "\nComplete evaluation report saved successfully!"
    )
