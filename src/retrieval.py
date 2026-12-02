"""
Pipeline for semantic retrieval of relevant documents from a vector database.

Converts a query into a vector representation and retrieves the most relevant documents from the database based on similarity.
"""
from __future__ import annotations

import re

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from rank_bm25 import BM25Okapi

from config import CHROMA_DIR, OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL, COLLECTION_NAME

from nltk.tokenize import sent_tokenize

def load_vector_store() -> Chroma:
    """
    Load the existing ChromaDB vector store.
    """
    embeddings = OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )
    
    return vector_store

def retrieve_relevant_chunks(query: str, vector_store: Chroma, k: int = 5) -> list:
    """Retrieve the top-k relevant opinion chunks using semantic similarity."""
    # Validate the retrieval parameters
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    # Retrieve more chunks to account for duplicate cases
    results = vector_store.similarity_search_with_relevance_scores(
        query=query.strip(),
        k=20
    )

    # Keep only the highest-scoring chunk from each unique case
    unique_cases = []
    seen_cases = set()

    # Iterate through the retrieval results
    for document, score in results:
        # Extract the case ID from the document metadata
        case_id = document.metadata.get("case_id")

        # Check if the case was already seen
        if case_id not in seen_cases:
            # If the case is new, add it to the seen cases set
            seen_cases.add(case_id)
            # Append the case and it's score to the unique cases list
            unique_cases.append((document, score))

        # End the loop
        if len(unique_cases) == k:
            break

    # Return the list of unique cases
    return unique_cases

def highlight_relevant_sentences(query: str, document: str, embeddings, top_n: int = 3) -> list:
    """Find the sentences most relevant to a user's query."""
    # Validate the parameters
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(document, str) or not document.strip():
        return []

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    
    # Split the document into sentences
    sentences = sent_tokenize(document)

    # Remove short sentence fragments
    sentences = [sentence.strip() for sentence in sentences if len(sentence.strip()) >= 8]

    if not sentences:
        return []

    # Convert the sentences into LangChain documents
    sentence_docs = [Document(page_content=sentence, metadata={"index": i}) for i, sentence in enumerate(sentences)]

    # Create an in-memory vector store
    vector_store = InMemoryVectorStore.from_documents(
        documents=sentence_docs,
        embedding=embeddings
    )

    # Retrieve the most relevant sentences
    results = vector_store.similarity_search_with_score(
        query=query,
        k=min(top_n, len(sentence_docs))
    )

    return results

def retrieve_full_opinion(case_id: str, vector_store: Chroma) -> str:
    """Retrieve and reconstruct the full opinion from its chunks."""
    # Retrieve all chunks associated with a case
    results = vector_store._collection.get(
        where={"case_id": case_id},
        include=["documents", 'metadatas']
    )

    # Extract the text chunks and metadata
    documents = results['documents']
    metadatas = results['metadatas']

    if not documents:
        return ""

    # Combine chunks in their original order
    chunks = sorted(zip(documents, metadatas), key=lambda x: x[1].get("chunk_index", 0))

    full_opinion = "\n".join(text for text, metadata in chunks)

    # Return the full opinion text
    return full_opinion

def tokenize_text(text: str) -> list[str]:
    """Tokenize text for BM25 keyword retrieval."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())

def build_bm25_index(vector_store: Chroma, batch_size: int = 250):
    """Build a BM25 index by retrieving ChromaDB documents in batches."""
    # Validate the batch size
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    # Get the total number of documents in the collection
    total_documents = vector_store._collection.count()

    # Check if the ChromaDB collection is empty
    if total_documents == 0:
        raise ValueError("No documents found in the ChromaDB collection.")

    # Create a list to store the documents
    documents = []

    # Retrieve documents in batches
    for offset in range(0, total_documents, batch_size):
        stored_data = vector_store.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"]
        )

        batch_documents = [
            Document(
                page_content=text,
                metadata=metadata or {}
            )
            for text, metadata in zip(
                stored_data["documents"],
                stored_data["metadatas"]
            )
            if text and text.strip()
        ]

        documents.extend(batch_documents)

    if not documents:
        raise ValueError("No valid text documents found.")

    # Tokenize the document corpus
    tokenized_corpus = [
        tokenize_text(document.page_content)
        for document in documents
    ]

    # Remove documents with no tokens
    valid_pairs = [
        (document, tokens)
        for document, tokens in zip(documents, tokenized_corpus)
        if tokens
    ]

    if not valid_pairs:
        raise ValueError("No documents contain valid tokens.")

    documents, tokenized_corpus = zip(*valid_pairs)

    # Build BM25 index
    bm25 = BM25Okapi(tokenized_corpus)

    print(f"BM25 index created with {len(documents):,} documents.")

    return bm25, list(documents)

def get_document_key(document: Document) -> tuple:
    """Create a key to identify the documents."""
    # Extract the document metadata
    metadata = document.metadata

    return (
        str(metadata.get("case_id", "")),
        str(metadata.get("opinion_index", "")),
        str(metadata.get("chunk_index", "")),
        document.page_content
    )

def hybrid_retrieval(query: str, vector_store: Chroma, bm25, bm25_documents: list[Document], k: int = 5, 
                     candidate_k: int = 50, rrf_constant: int = 60) -> list:
    """Retrieves and ranks opinion chunks using dense vector search, BM25, and RRF."""

    # Validate the retrieval parameters
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if k <= 0 or candidate_k <= 0 or rrf_constant <= 0:
        raise ValueError("k, candidate_k, and rrf_constant must be positive.")

    query = query.strip()

    # Retrieve candidates using semantic vector search
    vector_results = vector_store.similarity_search(
        query=query,
        k=candidate_k
    )

    # Retrieve candidates using BM25 keyword search
    query_tokens = tokenize_text(query)

    if not query_tokens:
        return []

    # Get the bm25 scores
    bm25_scores = bm25.get_scores(query_tokens)

    # Rank the indices of the scores and keep only the top-k candidates
    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )[:candidate_k]

    # Iterate through the top-k candidate indices and filter out irrelevant documents
    bm25_results = [
        bm25_documents[index]
        for index in bm25_indices
        if bm25_scores[index] > 0
    ]

    # Combine rankings using RRF
    fused_scores = {}
    document_lookup = {}

    for results in (vector_results, bm25_results):
        for rank, document in enumerate(results, start=1):
            document_key = get_document_key(document)

            rrf_score = 1 / (rrf_constant + rank)

            fused_scores[document_key] = (fused_scores.get(document_key, 0) + rrf_score)

            document_lookup[document_key] = document

    # Sort chunks by their combined RRF scores
    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # Keep only the highest-ranked chunk from each unique case
    unique_cases = []
    seen_cases = set()

    for document_key, score in ranked_results:
        document = document_lookup[document_key]
        case_id = document.metadata.get("case_id")

        # Use the document key if case_id is missing
        case_key = str(case_id) if case_id is not None else document_key

        if case_key in seen_cases:
            continue

        seen_cases.add(case_key)
        unique_cases.append((document, score))

        if len(unique_cases) == k:
            break

    return unique_cases
