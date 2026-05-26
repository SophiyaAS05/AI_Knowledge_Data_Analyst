# AI Knowledge-Driven Data Analyst Chatbot System

Streamlit app that combines dataset EDA and document RAG with FAISS + SentenceTransformers and OpenRouter LLM.

Quick start

1. Create a virtualenv and install:

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Create `.env` from `.env.example` and add your OpenRouter API key.

3. Run the app:

```bash
streamlit run app.py
```

Files
- `app.py`: Streamlit frontend
- `modules/`: core modules for data, documents, embeddings, RAG, and LLM
- `data/`, `documents/`, `vectorstore/`, `charts/`: storage folders

Notes
- The app requires an OpenRouter API key in `.env` as `OPENROUTER_API_KEY`.
- This is a starter implementation focusing on clarity and modularity.