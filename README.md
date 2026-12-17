# ScoutIQ AI

An AI-powered football scouting and tactical
intelligence platform using RAG.

## Data Source

Football event data provided by StatsBomb Open Data.
https://github.com/statsbomb/open-data

## Implemented Features

- Real football data ingestion using StatsBomb Open Data
- Football event preprocessing and aggregation
- Automated player text profile generation
- TF-IDF-based lexical retrieval
- Cosine similarity ranking
- Semantic search using Sentence Transformers
- 384-dimensional player profile embeddings
- Player-to-player profile similarity
- Persistent local embedding storage

## Embedding Model

sentence-transformers/all-MiniLM-L6-v2

## LLM Integration

ScoutIQ AI integrates a locally hosted Large
Language Model using Ollama.

Features:

- Local Llama 3.2 inference
- REST API-based LLM communication
- Reusable Python LLM client
- Structured prompt engineering
- Evidence-grounded scouting reports
- Source identification
- HTTP exception handling

### Local Model Setup

Install Ollama and download the model:

ollama pull llama3.2:3b

### Run the Scouting Demo

python -m src.scouting_demo

## Retrieval-Augmented Generation Pipeline

ScoutIQ AI implements a modular Retrieval-Augmented Generation pipeline for evidence-based football scouting.

### Architecture

User Query → Sentence Transformer → Qdrant Vector Search → Context Construction → Ollama LLM → Scouting Report

### Features

- Real football data from StatsBomb Open Data
- Semantic retrieval using 384-dimensional embeddings
- Persistent Qdrant vector storage
- Configurable Top-K retrieval and similarity thresholds
- Automated context and prompt construction
- Local LLM inference using Ollama
- Source identifiers and citation ID validation
- Insufficient-evidence handling
- Basic retrieval evaluation using Precision@K, Recall@K and reciprocal rank

### Running the Application

Build the vector index:

`python -m src.rag_indexer`

Start the scouting assistant:

`python main.py`

Evaluate retrieval:

`python -m src.evaluate_retrieval`

### Limitations

Semantic similarity does not directly measure football ability. Generated recommendations require verification against the original player statistics. Citation identifier validation does not guarantee factual correctness.

### Data Attribution

Football event data is provided by StatsBomb Open Data. Dataset usage is subject to the applicable StatsBomb terms.

## Advanced Player Recommendation Engine

ScoutIQ AI combines semantic retrieval with a deterministic statistical recommendation engine for football scouting.

### Features

- Structured filtering by player position, team and minimum event statistics.
- Feature engineering with per-90 metrics when reliable playing-time data is available.
- Position-specific feature normalization and weighted scoring.
- Deterministic player ranking and configurable Top-K recommendations.
- Explainable feature-level score contributions.
- LLM-generated scouting reports grounded in ranked statistical evidence.
- Recommendation source references and citation identifier validation.
- Automated unit testing using Pytest.

### Running the Recommendation Engine

Prepare player features:

`python -m src.feature_engineering`

Test statistical recommendations:

`python -m src.recommendation_engine`

Launch the recommendation assistant:

`python -m src.recommendation_demo`

Run ranking tests:

`python -m pytest tests/test_player_ranker.py -v`

### Limitations

Recommendation scores are based on manually configured statistical weights and are not validated measures of overall football ability. Recorded event totals may be influenced by playing time, team tactics and dataset coverage. The system is intended to support scouting decisions rather than replace professional scouting judgement.