"""
Pipeline for summarizing the case opinions using Gemini
"""
from __future__ import annotations

import os
import time
import logging
from typing import Optional

from dotenv import load_dotenv
from google import genai
from langchain_chroma import Chroma

from config import GEMINI_GENERATION_MODEL
from .retrieval import build_bm25_index, hybrid_retrieval, retrieve_full_opinion

load_dotenv()

# Configure 
class GeminiSummarizer:
    """Generate legal case summaries using Gemini."""

    try:
        load_dotenv()
        GOOGLE_API_KEY= os.getenv('GOOGLE_API_KEY')
    except Exception as e:
         print(f"Please add your GOOGLE_API_KEY to your .env file. Error: {e}")

    def __init__(self, api_key: str = GOOGLE_API_KEY, model: str = GEMINI_GENERATION_MODEL):
        self.api_key = api_key
        self.client = genai.Client(api_key=api_key)
        self.model = model
        
    def summarize_text(self, document: str, case_name: str = "Unknown", query: str | None = None) -> str:
        """Summarize the document's text"""

        prompt = f"""
        You are a legal research assistant specializing in intellectual property and copyright law.

        Summarize the following court opinion.

        CASE NAME: {case_name}

        RESEARCH QUESTION:
        {query if query else "No specific research question provided."}

        SOURCE TEXT:
        {document}

        Provide a grounded summary with the following sections:

        1. Case Overview:
        - Briefly explain the case.

        2. Relevant Facts:
        - Identify the important facts of the case.

        3. Legal Issue:
        - Identify the relevant intellectual property or copyright issue within the case.

        4. Court Reasoning:
        - Explain the court's legal analysis and reasoning.

        5. Holding and Outcome:
        - Explain the court's decision or judge's ruling based on the source text.

        6. Relevance to Research Question
        - Explain how the case relates to the research question.

        7. Key Takeaways
        - Provide 2-4 concise bullet points highlighting the most important findings.

        IMPORTANT INSTRUCTIONS:
        - Use only information supported by the source text.
        - Do not invent facts, legal arguments. or court holdings.
        - Distinguish allegations from the court's findings.
        - If information is unavailable, explicitly say so.
        - Do not present the summary as legal advice.
        """

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "temperature": 0.2,
                "max_output_tokens": 2000
            }
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty summary.")

        return response.text.strip()

    def summarize_case(self, query: str, vector_store: Chroma, k: int = 5) -> list:
        """Retrieve relevant cases, reconstruct their complete opinions, and generate summaries."""

        # Build the BM25 keyword search index
        bm25, bm25_documents = build_bm25_index(vector_store=vector_store, batch_size=250)

        # Retrieve the top-k relevant cases using the hybrid retrieval model
        relevant_cases = hybrid_retrieval(
            query=query,
            vector_store=vector_store,
            bm25=bm25,
            bm25_documents=bm25_documents,
            k=k,
            candidate_k=100,
            rrf_constant=60
        )

        """
        # Retrieve the top-k relevant cases using the hybrid retrieval model
        relevant_cases = retrieve_relevant_chunks(
            query=query,
            vector_store=vector_store,
            k=k
        )
        """

        summaries = []

        # Summarize each retrieved case
        for document, score in relevant_cases:
            # Extract the case metadata
            case_id = document.metadata.get("case_id")
            case_name = document.metadata.get("case_name", "Unknown")
            court_name = document.metadata.get("court_full_name", "Unknown")
            date_filed = document.metadata.get("date_filed", "Unknown")

            # Retrieve all chunks for the case
            full_document = retrieve_full_opinion(
                case_id=case_id,
                vector_store=vector_store
            )

            if not full_document:
                continue

            summary = self.summarize_text(
                document=full_document,
                case_name=case_name,
                query=query
            )

            summaries.append({
                "case_id": case_id,
                "case_name": case_name,
                "court_name": court_name,
                "date_filed": date_filed,
                "relevance_score": score,
                "full_document": full_document,
                "summary": summary
            })

        return summaries
