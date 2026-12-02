# North Carolina Intellectual Property and Copyright Case Search Assistant

## Overview

This North Carolina Intellectual Property and Copyright Case Search Assistant is a semantic search application designed to help legal researchers find relevant North Carolina intellectual property and copyright cases based on a user's query.

The application uses text embeddings, keyword-based retrieval (BM25), and hybrid ranking (BM25 + Dense Vector Search + RRF) to retrieve and rank the top five relevant court cases based on a user's query and identify passages within court opinions that are relevant to the query. Source-grounded case summaries are generated using the Gemini 3.5 Flash-Lite model.

The Streamlit application provides an interactive interface where users can view ranked search results, review relevant passages, and examine Gemini-generated case summaries.

### Features

* Semantic Search: Search North Carolina intellectual property and copyright cases using natural-language queries.

* Dense Vector Retrieval: Retrieve relevant court opinions using semantic similarity between query and document embeddings.

* Hybrid Retrieval: Combine dense vector retrieval with BM25 keyword-based retrieval to capture both semantic relevance and keyword matches.

* Case Ranking: Combine retrieval rankings using Reciprocal Rank Fusion (RRF) to produce a unified ranking of relevant cases.

* Relevant Passage Identification: Identify and highlight passages within court opinions that relate to the user's query.

* LLM-Generated Summaries: Generate source-grounded summaries of retrieved court opinions using Google's Gemini API.

* Streamlit Interface: Explore search results, case information, highlighted passages, and generated summaries through Streamlit.

## Data Source

This project uses the [COLD Cases](https://huggingface.co/datasets/harvard-lil/cold-cases) dataset from Harvard Law School's Library Innovation Lab.

The dataset is filtered to extract North Carolina court cases potentially related to intellectual property and copyright. The resulting dataset is saved locally as ```data/raw/nc_ip_cases.csv```.

## Project Structure
```text
Legal-Case-Search/
├── data/
│   └── raw/
│       └── nc_ip_opinions.csv # Generated locally
│   └── processed/
│       ├── nc_ip_opinion_chunks.csv # Generated locally
│       └── qwen_relevance_labels.csv # Cached relevance labels
├── src/
│   ├── __init.py__/
│   ├── prepare_data.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── summarization.py
│   ├── retrieval_evaluation.py
│   └── summary_evaluation.py
├── chroma_db/ # Generated locally; not committed
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
└── .env.example
```

## Setup
Follow these steps after cloning the repo.

**Prerequisites:** 

* Python 3.11 installed

* Ollama installed and running locally.

* Google Gemini API key for generating case summaries.


* Hugging Face account and access token, if required to access the dataset or other gated resources.

* Ollama embedding model downloaded locally (e.g., nomic-embed-text).

```
# Create a virtual enviroment
python3.11 -m venv .venv

# Mac/Linux OS: Activate the virtual enviroment
source .venv/bin/activate

# Windows OS: Activate the virtual enviroment
.venv/Scripts/activate

# Install the dependencies
pip install -r requirements.txt

# Mac/Linux OS: Add API keys to your .env file
cp .env.example .env

# Window OS: Add API keys to your .env file
copy .env.example .env
```

**Install the Embedding Model:**
Make sure Ollama is running, then download the embedding model:
```
ollama pull nomic-embed-text
```

## Running the Data Preprocessing Pipeline
From the project root, run the following commands in order:
```
python -m src.prepare_opinions
python -m src.preprocessing
python -m src.embeddings
```

This pipeline extracts North Carolina intellectual property and copyright cases from the Harvard COLD Cases dataset, cleans and chunks the opinions, and generates vector embeddings using Ollama's nomic-embed-text model. The embeddings, text chunks, and associated metadata are stored in ChromaDB for semantic search and retrieval.

## Retrieval Methodology

The application implements the hybrid retrieval model to identify relevant court opinions. Hybrid retrieval combines dense vector retrieval with BM25 keyword-based retrieval to leverage the strengths of both approaches.

The implementation:

1. Performs dense vector retrieval using ChromaDB to identify semantically relevant opinion chunks.

2. Performs BM25 retrieval to identify opinion chunks with relevant keyword matches.

3. Combines the two ranked result lists using Reciprocal Rank Fusion (RRF).

4. Groups retrieved chunks by case ID to consolidate results belonging to the same court opinion.

5. Ranks the candidate cases and returns the top five results.

## Running the Streamlit Application

After completing the preprocessing pipeline and generating the vector database, launch the application from the project root:

```
streamlit run app.py
```

## Evaluation

The retrieval and summarization components are evaluated separately.

### 1. Retrieval Evaluation

Dense vector retrieval and hybrid retrieval are evaluated to compare their effectiveness in identifying and ranking relevant court cases.

The evaluation uses a benchmark dataset containing search queries and relevance labels for the corresponding court cases.

The following metrics are used:

* Precision@K: Measures the proportion of relevant cases among the top K retrieved results.

* NDCG@K (Normalized Discounted Cumulative Gain): Evaluates ranking quality by assigning greater importance to relevant results appearing higher in the ranking.

The evaluation compares the dense vector retrieval baseline against the hybrid retrieval approach at K = 5 and K = 10.

### 2. LLM Summary Evaluation

The quality of generated case summaries is evaluated using Ragas metrics.

The following metrics are used:

* Summary Score: Assesses the overall quality of generated summaries.

* Faithfulness: Measures whether generated summaries are supported by the source context.

* Context Utilization: Evaluates how effectively the generated summaries use the retrieved source information.

These metrics help assess whether the LLM generates accurate, relevant, and source-grounded summaries.

### 3. Running the Evaluation

From the project root directory, run:

```
# To evaluate the retrieval models
python -m src.retrieval_evaluation

# To evaluate the generated summaries
python -m src.summary_evaluation
```

The evaluation scripts executes the configured retrieval and summarization evaluation workflows.

Before conducting evaluation:

* Complete the data preprocessing pipeline.

* Ensure the ChromaDB vector database has been generated.

* Ensure Ollama is running and the required models are available.

* Configure the required API keys in the .env file.

* Ensure the benchmark queries and relevance labels required by the evaluation script are available.

The evaluation results can be used to compare dense and hybrid retrieval performance and assess the quality of LLM-generated summaries.

## Notes

* The preprocessing pipeline must be completed before running the Streamlit application or retrieval evaluation.

* Ollama must be running locally to generate embeddings.

* A valid Google Gemini API key is required for LLM-generated summaries and any Gemini-based evaluation components.


