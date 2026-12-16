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