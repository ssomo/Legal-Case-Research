"""
Evaluates the performance of the retrieval models.
"""
from __future__ import annotations

import pandas as pd
import json
import os
import time
from sklearn.metrics import ndcg_score
from langchain_ollama import ChatOllama

from src.retrieval import load_vector_store, retrieve_relevant_chunks, build_bm25_index, hybrid_retrieval
from config import OLLAMA_EVALUATION_MODEL, OLLAMA_BASE_URL, PROCESSED_DIR, QWEN_LABELS_PATH

def calculate_precision_k(retrieved_ids: list, relevant_cases: set, k: int = 5) -> float:
    """Calculates Precision@K of the retrieval results."""

    # Validation check
    if k <= 0:
        raise ValueError("K must be greater than zero.")

    # Extracts the top K retrieved results
    top_k = retrieved_ids[:k]

    # Count how many retrieved cases appear in the validation case set
    relevant = sum(1 for case_id in top_k if case_id in relevant_cases)

    # Calculate the proportion of relevant cases in the top-k results
    return float(relevant / k)

def calculate_ndcg_k(retrieved_cases: list, relevant_cases: set, k: int = 5) -> float:
    """Calculates NDCG@K (Normalized Discounted Cumulative Gain) of the retrieval results."""

    # Validation check
    if k <= 0:
        raise ValueError("K must be greater than zero.")

    # Extracts the top K retrieved results
    top_k = retrieved_cases[:k]

    # Returns 0 if no cases were retrieved
    if not top_k:
        return 0.0

    # Assign binary relevance labels based on whether each retrieved case is in the ground-truth set
    true_relevance = [[1 if document.metadata.get("case_id") in relevant_cases else 0 for document, score in top_k]]

    # Use the retrieval similarity scores to determine the predicted ranking
    predicted_scores = [[score for document, score in top_k]]

    # Calculate the NDCG@K score
    return float(ndcg_score(true_relevance, predicted_scores, k=k))

def evaluate_dense_retrieval(queries: list, k: int = 5) -> list:
    """Evaluates dense vector retrieval using Precision@K and NDCG@K."""

    # Load the vector store
    vector_store = load_vector_store()

    # Create a list to store the evaluation results
    results = []

    # Load Qwen-generated relevance labels
    qwen_labels = pd.read_csv(QWEN_LABELS_PATH)

    # Iterate through each test query, retrieve the opinion chunks for that query, and evaluate the retrieval results
    for i in queries:
        # Extract the query
        query = i["query"]

        # Filter the qwen relevance labels by query
        query_labels = qwen_labels[qwen_labels["query"] == query]
        
        # Filter for cases that are relevant & highly relevant (i.e cases with relevance grades >= 2)
        qwen_relevant_cases = set(query_labels[query_labels['relevance_grade'] >= 2]['case_id'])

        # Get the relevant case ids from the human-labeled set
        relevant_case_ids = set(i["relevant_case_ids"])

        # Retrieve the relevant chunks
        retrieved_cases = retrieve_relevant_chunks(
             query=query,
             vector_store=vector_store,
             k=k
        )

        # Extract the case ids from the retrieved chunks
        retrieved_ids = [document.metadata.get("case_id") for document, score in retrieved_cases]

        # Calculate the precision@k score for the human labeled set
        precision_k = calculate_precision_k(retrieved_ids=retrieved_ids, relevant_cases=relevant_case_ids, k=k)

        # Calculate the precision@k score for the Qwen labeled set
        qwen_precision_k = calculate_precision_k(retrieved_ids=retrieved_ids, relevant_cases=qwen_relevant_cases, k=k)

        # Calculate the ndcg@k score for the human labeled set
        ndcg_k = calculate_ndcg_k(retrieved_cases=retrieved_cases, relevant_cases=relevant_case_ids, k=k)

        # Calculate the ndcg@k score for the Qwen labeled set
        qwen_ndcg_k = calculate_ndcg_k(retrieved_cases=retrieved_cases, relevant_cases=qwen_relevant_cases, k=k)

        # Append the evaluation results
        results.append({
            "Query": query,
            "Retrieved Cases": len(retrieved_cases),
            "Human-Labeled Precision@K": precision_k,
            "Human-Labeled NDCG@K": ndcg_k,
            "Qwen-Labeled Precision@K": qwen_precision_k,
            "Qwen-Labeled NDCG@K": qwen_ndcg_k
        })

    # Return a dataframe of the evaluation results
    return pd.DataFrame(results)

def evaluate_hybrid_retrieval(queries: list, k: int = 5) -> list:
    """Evaluates the hybrid retrieval (dense vector search, BM25, and RRF) using Precision@K and NDCG@K."""

    # Load the vector store
    vector_store = load_vector_store()

    # Build the BM25 keyword search index
    bm25, bm25_documents = build_bm25_index(vector_store, batch_size=250)

    results = []

    # Create a dataframe with the qwen_relevance_labels
    qwen_labels = pd.read_csv(QWEN_LABELS_PATH)

    # Iterate through each test query, retrieve the opinion chunks for that query, and evaluate the retrieval results
    for i in queries:
        # Extract the query
        query = i["query"]

        # Filter the qwen relevance labels by query
        query_labels = qwen_labels[qwen_labels["query"] == query]
                
        # Filter for cases that are relevant & highly relevant (i.e cases with relevance grades >= 2)
        qwen_relevant_cases = set(query_labels[query_labels['relevance_grade'] >= 2]['case_id'])

        # Relevant case_ids from the human_labeled set
        relevant_case_ids = set(i["relevant_case_ids"])

        # Retrieve the relevant chunks from the hybrid retrieval model
        retrieved_cases = hybrid_retrieval(
            query=query,
            vector_store=vector_store,
            bm25=bm25,
            bm25_documents=bm25_documents,
            k=k,
            candidate_k=100,
            rrf_constant=60
        )

        # Extract the case ids
        retrieved_ids = [document.metadata.get("case_id") for document, score in retrieved_cases]

        # Calculate the precision@k score for the human labeled set
        precision_k = calculate_precision_k(retrieved_ids=retrieved_ids, relevant_cases=relevant_case_ids, k=k)

        # Calculate the precision@k score for the Qwen labeled set
        qwen_precision_k = calculate_precision_k(retrieved_ids=retrieved_ids, relevant_cases=qwen_relevant_cases, k=k)
        
        # Calculate the ndcg@k score for the human labeled set
        ndcg_k = calculate_ndcg_k(retrieved_cases=retrieved_cases, relevant_cases=relevant_case_ids, k=k)
        
        # Calculate the ndcg@k score for the Qwen labeled set
        qwen_ndcg_k = calculate_ndcg_k(retrieved_cases=retrieved_cases, relevant_cases=qwen_relevant_cases, k=k)

        # Append the evaluation results
        results.append({
            "Query": query,
            "Retrieved Cases": len(retrieved_cases),
            "Human-Labeled Precision@K": precision_k,
            "Human-Labeled NDCG@K": ndcg_k,
            "Qwen-Labeled Precision@K": qwen_precision_k,
            "Qwen-Labeled NDCG@K": qwen_ndcg_k
        })

    return pd.DataFrame(results)


def group_retrieved_cases(retrieved_chunks, max_passages=2, max_chars_per_passage=1200):
    """Group retrieved chunks by case and retain passages."""
    # Create a dictionary to organize retrieved chunks by their case IDs
    candidates = {}

    # Iterate through the retrieved chunks in order of their original retrieval ranking
    for rank, (document, score) in enumerate(retrieved_chunks, start=1):
        metadata = document.metadata

        # Extract the case ID
        case_id = metadata.get("case_id")

        # Skip chunks that don't have a case ID
        if case_id is None:
            continue

        # Convert the case IDs to strings
        case_id = str(case_id)

        # Extract the opinion text and limit its length
        passage = document.page_content.strip()[:max_chars_per_passage]

        # Skip empty opinion text
        if not passage:
            continue

        # Create a candidate case the first time a case is seen
        if case_id not in candidates:
            candidates[case_id] = {
                "case_id": case_id,
                "case_name": metadata.get("case_name", "Unknown"),
                "passages": [],
                "retrieval_rank": rank,
                "retrieval_score": float(score)
            }

        candidate = candidates[case_id]

        # Keep the maximum number of unique passages per case
        if passage not in candidate["passages"]:
            if len(candidate["passages"]) < max_passages:
                candidate["passages"].append(passage)

    results = []

    # For each case, combine the passages into one opinion text
    for candidate in candidates.values():
        candidate["opinion_text"] = "\n\n".join(candidate.pop("passages"))
        results.append(candidate)

    return results

def initialize_relevance_evaluator():
    """Initialize Qwen model for relevance annotation."""

    return ChatOllama(
        model=OLLAMA_EVALUATION_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        format="json",
        num_ctx=16384
    )

def label_case_relevance(query: str, case: dict, llm) -> dict:
    """Assign a graded relevance label using representative opinion passages."""
    
    # Prompt the Qwen model to grade the relevance of the case to the research question.
    prompt = f"""
    Evaluate the relevance of this North Carolina court case
    to the following legal search query.

    QUERY:
    {query}

    CASE:
    {case['case_name']}

    OPINION EXCERPTS:
    {case['opinion_text']}

    Assign a relevance grade:

    0 = Not relevant.
    1 = Marginally relevant.
    2 = Relevant.
    3 = Highly relevant.

    Evaluate substantive legal relevance, not keyword overlap.
    Use only the provided evidence.

    Return JSON:
    {{
        "relevance_grade": 0,
        "label": "Not relevant",
        "reasoning": "Brief explanation"
    }}
    """

    # Generate the relevance assesment from Qwen
    response = llm.invoke(prompt)
    # Parse the model's JSON response into a dictionary
    result = json.loads(response.content)

    # Extract the assigned relevance grade and convert it into an integer
    grade = int(result["relevance_grade"])

    # Validate the relevance grade value
    if grade not in [0, 1, 2, 3]:
        raise ValueError("Invalid relevance grade.")

    return {
        "query": query,
        "case_id": case['case_id'],
        "case_name": case['case_name'],
        "relevance_grade": grade,
        "label": result["label"],
        "reasoning": result["reasoning"]
    }

def create_relevance_labels(query: str, dense_results: list, hybrid_results: list, llm) -> list:
    """Generate and cache relevance labels for unique cases retrieved by dense and hybrid search."""
    
    # Define a persistent CSV file to cache previously generated labels
    cache_path = QWEN_LABELS_PATH
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    # Load previously generated labels to avoid having the LLM repeat evaluations for cases that have already been evaluated
    if os.path.exists(cache_path):
        cache_df = pd.read_csv(cache_path)

        cached_labels = {
            (str(row["query"]), str(row["case_id"])): row.to_dict()
            for _, row in cache_df.iterrows()
        }
    else:
        cached_labels = {}

    # Combine candidate cases retrieved from both models to create a shared evaluation pool for the models
    candidates = {}

    for case in dense_results + hybrid_results:
        case_id = str(case["case_id"])
        # Merge
        if case_id not in candidates:
            candidates[case_id] = {
                **case,
                "passages": case["opinion_text"].split("\n\n")
            }
        else:
            existing = candidates[case_id]

            for passage in case["opinion_text"].split("\n\n"):
                if (passage not in existing["passages"] and len(existing["passages"]) < 3):
                    existing["passages"].append(passage)

    labeled_cases = []

    # Evaluate each unique case only once
    for index, case in enumerate(candidates.values(), start=1):
        cache_key = (query, str(case["case_id"]))

        # Reuse existing label
        if cache_key in cached_labels:
            print(f"Using cached label: {case['case_name']}")
            labeled_cases.append(cached_labels[cache_key])
            continue

        print(f"Labeling case {index}/{len(candidates)}: " f"{case['case_name']}")

        case["opinion_text"] = "\n\n".join(case["passages"][:3])

        start_time = time.perf_counter()

        try:
            label = label_case_relevance(
                query=query,
                case=case,
                llm=llm
            )

            elapsed = time.perf_counter() - start_time

            print(f"Completed in {elapsed:.1f} seconds")

            # Save immediately
            pd.DataFrame([label]).to_csv(
                cache_path,
                mode="a",
                header=not os.path.exists(cache_path)
                or os.path.getsize(cache_path) == 0,
                index=False
            
            )
            labeled_cases.append(label)

        except Exception as e:
            print(
                f"Failed to label {case['case_name']}: {e}"
            )

    return labeled_cases


def evaluate_all_queries(queries: list, candidate_k: int):
    """Generate relevance labels from the combined dense & hybrid retrieval candidate pools."""

    vector_store = load_vector_store()

    # Build BM25 index once
    bm25, bm25_documents = build_bm25_index(vector_store, batch_size=250)

    # Initialize Qwen once
    llm = initialize_relevance_evaluator()

    all_labels = []

    for item in queries:

        query = item["query"]

        query_start = time.perf_counter()

        print(f"Evaluating query: {query}")
        print("=" * 60)

        # Retrieve dense vector search candidates
        dense_chunks = retrieve_relevant_chunks(
            query=query,
            vector_store=vector_store,
            k=candidate_k
        )

        # Retrieve hybrid search candidates
        hybrid_chunks = hybrid_retrieval(
            query=query,
            vector_store=vector_store,
            bm25=bm25,
            bm25_documents=bm25_documents,
            k=candidate_k,
            candidate_k=candidate_k,
            rrf_constant=60
        )

        # Group chunks into unique legal cases
        dense_cases = group_retrieved_cases(dense_chunks)

        hybrid_cases = group_retrieved_cases(hybrid_chunks)

        print(f"Dense unique cases: {len(dense_cases)}")
        print(f"Hybrid unique cases: {len(hybrid_cases)}")

        # Generate shared relevance labels
        labels = create_relevance_labels(
            query=query,
            dense_results=dense_cases,
            hybrid_results=hybrid_cases,
            llm=llm
        )

        all_labels.extend(labels)

        elapsed = (time.perf_counter() - query_start) / 60

        print(f"Query completed in {elapsed:.2f} minutes")

    return pd.DataFrame(all_labels)

if __name__ == "__main__":
     # Create a list of queries to test the retrieval results
    test_queries = [
        {
            "query": "Can a company prevent another business from making unauthorized copies of copyrighted music recordings?",
            "relevant_case_ids": {1260766, 1438504}
        },
        {
            "query": "What legal remedies are available when a business misappropriates another company's trade secrets?",
            "relevant_case_ids": {1247547, 1156110, 1201747}
        },
        {
            "query": "What must an employer demonstrate to enforce restrictions protecting confidential business information and trade secrets?",
            "relevant_case_ids": {1156110, 1247547, 4618660}
        },
        {
            "query": "What constitutes patent infringement involving competing furniture designs or products?",
            "relevant_case_ids": {1398773, 2501294}
        },
        {
            "query": "Can a patent owner recover unpaid royalties under a patent licensing agreement?",
            "relevant_case_ids": {1200788, 1209383, 2353756, 8789858, 2390759, 1892369}
        },
        {
            "query": "What legal protections are available against trademark infringement and the sale of competing products using another company's brand?",
            "relevant_case_ids": {1224253, 1974366, 1574216, 2157545}
        },
        {
            "query": "What constitutes unfair competition when a former employee or competing business uses proprietary business information?",
            "relevant_case_ids": {1201747, 1247547, 1156110, 3928508, 2503086}
        },
        {
            "query": "Can a company obtain an injunction to prevent the unauthorized use of its copyrighted recordings?",
            "relevant_case_ids": {1260766, 2532899, 1465411, 1600081, 7324949}
        },
        {
            "query": "Does an insurance policy cover claims involving copyright infringement or unfair competition in advertising?",
            "relevant_case_ids": {1205961, 1210835, 1404498, 1273174, 2345027}
        },
        {
            "query": "What legal issues arise when a company licenses patented technology to another manufacturer in exchange for royalties?",
            "relevant_case_ids": {1200788, 1209383, 2353756, 8789858, 2390759, 1892369}
        }
    ]

    # Generates the qwen-labels for the cases
    labels = evaluate_all_queries(queries=test_queries, candidate_k=20)
    print(labels)


    # Evaluate the dense retrieval results at K = 5
    dense_results = evaluate_dense_retrieval(queries=test_queries, k=5)

    # Evaluate the dense vector search retrieval results at K =5
    print("Dense Vector Search Retrieval Results:")
    print("_" * 50)
    print(dense_results.to_string())
    print("\nAverage Precision@5 Using the Human-Labeled Dataset:", dense_results["Human-Labeled Precision@K"].mean())
    print("Average NDCG@5 Using the Human-Labeled Dataset:", dense_results["Human-Labeled NDCG@K"].mean())
    print("\nAverage Precision@5 Using the Qwen-Labeled Dataset:", dense_results["Qwen-Labeled Precision@K"].mean())
    print("Average NDCG@5 Using the Qwen-Labeled Dataset:", dense_results["Qwen-Labeled NDCG@K"].mean())

    # Evaluate the hybrid retrieval results at K = 5
    hybrid_results = evaluate_hybrid_retrieval(queries=test_queries, k=5)
    print("Hybrid Retrieval Results:")
    print("_" * 50)
    print(hybrid_results.to_string())
    print("\nAverage Precision@5 Using the Human-Labeled Dataset:", hybrid_results["Human-Labeled Precision@K"].mean())
    print("Average NDCG@5 Using the Human-Labeled Dataset:", hybrid_results["Human-Labeled NDCG@K"].mean())
    print("\nAverage Precision@5 Using the Qwen-Labeled Dataset :", hybrid_results["Qwen-Labeled Precision@K"].mean())
    print("Average NDCG@5 Using the Qwen-Labeled Dataset:", hybrid_results["Qwen-Labeled NDCG@K"].mean())

    # Evaluate the dense retrieval results at K = 10
    dense_results = evaluate_dense_retrieval(queries=test_queries, k=10)
    print("\nDense Vector Search Retrieval Results:")
    print("_" * 50)
    print(dense_results.to_string())
    print("\nAverage Precision@10 Using the Human-Labeled Dataset:", dense_results["Human-Labeled Precision@K"].mean())
    print("Average NDCG@10 Using the Human-Labeled Dataset:", dense_results["Human-Labeled NDCG@K"].mean())
    print("\nAverage Precision@10 Using the Qwen-Labeled Dataset:", dense_results["Qwen-Labeled Precision@K"].mean())
    print("Average NDCG@10 Using the Qwen-Labeled Dataset:", dense_results["Qwen-Labeled NDCG@K"].mean())

    # Evaluate the hybrid retrieval results at K = 10
    hybrid_results = evaluate_hybrid_retrieval(queries=test_queries, k=10)
    print("Hybrid Retrieval Results:")
    print("_" * 50)
    print(hybrid_results.to_string())
    print("\nAverage Precision@10 Using the Human-Labeled Dataset:", hybrid_results["Human-Labeled Precision@K"].mean())
    print("Average NDCG@10 Using the Human-Labeled Dataset:", hybrid_results["Human-Labeled NDCG@K"].mean())
    print("\nAverage Precision@10 Using the Qwen-Labeled Dataset :", hybrid_results["Qwen-Labeled Precision@K"].mean())
    print("Average NDCG@10 Using the Qwen-Labeled Dataset:", hybrid_results["Qwen-Labeled NDCG@K"].mean())
    


    



