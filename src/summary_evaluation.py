"""
Evaluates the quality of the generated summaries.
"""
from __future__ import annotations

import os
import pandas as pd
import time
import asyncio
from dotenv import load_dotenv
from google import genai

from ragas.llms import llm_factory
from ragas.metrics.collections import SummaryScore, Faithfulness, ContextUtilization, AnswerRelevancy

from src.retrieval import load_vector_store, retrieve_relevant_chunks
from src.summarization import GeminiSummarizer

from config import GEMINI_GENERATION_MODEL

load_dotenv()

def initialize_summary_evaluator():
    """Initialized the Gemini 3.5 Flash-Lite model to use for evaluation."""
    # Get the Ollama API
    api_key = os.getenv("GOOGLE_API_KEY")
    
    # Initialize the client
    client = genai.Client(api_key=api_key)

    # Initialize the gemini model
    eval_llm = llm_factory(
        GEMINI_GENERATION_MODEL,
        provider='google',
        client=client
    )
    
    # Return the metrics
    return {
        "summarization": SummaryScore(llm=eval_llm),
        "faithfulness": Faithfulness(llm=eval_llm),
        "context_util": ContextUtilization(llm=eval_llm)
    }


def evaluate_summary(summary: str, source_document: str, query: str, evaluator: dict) -> dict:
    """
    Evaluate the Gemini-generate case summary using Ragas.

    Metrics:
        SummaryScore: Measures summary conciseness and coverage.
        Faithfulness: Measures the summary's factual consistency with the source opinion.
        ContextUtilization: Measures how well the summary uses the source.
    """

    # Check if the summary or source document exists
    if not summary or not source_document:
        raise ValueError("The summary and the source document cannot be empty.")

    summarization = evaluator["summarization"]
    faithfulness = evaluator["faithfulness"]
    context_util = evaluator["context_util"]

    # Get the results of each Ragas metric
    summarization_result = summarization.score(
        reference_contexts=[source_document],
        response=summary
    )

    faithfulness_result = faithfulness.score(
        user_input=query,
        response=summary,
        retrieved_contexts=[source_document]
    )

    context_result = context_util.score(
        user_input=query,
        response=summary,
        retrieved_contexts=[source_document]
    )

    return {
        "Summary Score": summarization_result.value,
        "Faithfulness Score": faithfulness_result.value,
        "Context Utilization Score": context_result.value
    }

def main(queries, summarizer, vector_store, evaluator):
    """Main function for executing summary evaluations on all test queries."""
    # Create an empty list to store the summary evaluation results
    eval_results = []

    # Loop through each test query
    for idx, item in enumerate(queries, start=1):

        query = item['query']

        print(f"Query {idx}: {query}")
        print("_" * 50)

        # Generate summaries for the current query
        summaries = summarizer.summarize_case(query=query, vector_store=vector_store,k=5)

        # Evaluate each generated summary
        for rank, case in enumerate(summaries, start=1):

            print(f"\nEvaluating Case {rank}: {case['case_name']}")

            # Evaluate the summary
            try:
                results = evaluate_summary(
                    summary=case['summary'],
                    source_document=case['full_document'],
                    query=query,
                    evaluator=evaluator
                )

                # Append the evaluation results to the list
                eval_results.append({
                    "Case Name": case['case_name'],
                    "Summary Score": results["Summary Score"],
                    "Faithfulness Score": results["Faithfulness Score"],
                    "Context Utilization": results["Context Utilization Score"]
                })

            except Exception as e:
                print(f"Evaluation failed for Case {rank}: {e}")

            # Wait 50 secs before evaluating the next case to handle rate limits
            time.sleep(50)

    # Return a dataframe with the summary evaluation results
    return pd.DataFrame(eval_results)

if __name__ == "__main__":
    # Initialize the Gemini summarizer
    summarizer = GeminiSummarizer()
    # Initialize the vector store
    vector_store = load_vector_store()
    # Initialize Qwen evaluator
    evaluator = initialize_summary_evaluator()

     # Create a list of queries to test the summaries
    test_queries = [
        {"query": "Can a company prevent another business from making unauthorized copies of copyrighted music recordings?"},
        {"query": "What legal remedies are available when a business misappropriates another company's trade secrets?"},
        {"query": "What must an employer demonstrate to enforce restrictions protecting confidential business information and trade secrets?"}
    ]

    # Evaluate the generated summaries
    summary_eval = main(queries=test_queries, summarizer=summarizer, vector_store=vector_store, evaluator=evaluator)

    # Display the summary evaluation results
    print("Summary Evaluation:")
    print("_" * 50)

    if not summary_eval.empty:
        print(summary_eval)
        print(f"\nAverage Summary Score:{summary_eval['Summary Score'].mean()}")
        print(f"Average Faithfulness Score:{summary_eval['Faithfulness Score'].mean()}")
        print(f"Average Context Utilization Score:{summary_eval['Context Utilization'].mean()}")
    else:
        print("No generated summaries are available to evaluate.")



