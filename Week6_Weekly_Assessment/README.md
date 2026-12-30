# Week 6 – Weekly Assessment

Four-task implementation for Embeddings + Vector Databases.

## Contents
- Task 1: local/API embeddings, cosine similarity, similarity matrix, semantic search, duplicate detection and K-Means.
- Task 2: PDF/DOCX/TXT extraction, fixed/sentence/recursive chunking, metadata, citation strings and stable IDs.
- Task 3: FAISS exact vs HNSW benchmark and Qdrant cosine collection with upsert, filtered search and source deletion.
- Task 4: FastAPI `/health`, `/documents`, `/search`, API-key protection, retrieval metrics and pytest tests.

## Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

## Run
```bash
python -m app.task1
python -m app.task2
python -m app.task3
python -m app.evaluation
uvicorn app.api:app --reload
pytest -q
```

Set `OPENAI_API_KEY` for the API embedding comparison. The API uses `X-API-Key`; set `SEARCH_API_KEY` before deployment. Never commit `.env`, keys or passwords.

The five documents in `data/documents/` are synthetic sample policy/manual documents. Timing and retrieval metrics are generated on the machine where the code is run; no benchmark values are fabricated.
