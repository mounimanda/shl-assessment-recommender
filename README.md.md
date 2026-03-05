# SHL Assessment Recommendation Engine

An intelligent RAG-based recommendation system that matches job descriptions with relevant SHL assessments using AI-powered semantic search.

## 🚀 Features
- **Semantic Search**: Uses Sentence-BERT embeddings for intelligent matching
- **Query Understanding**: Extracts skills, duration constraints, and preferences
- **Fast Retrieval**: FAISS vector database for millisecond response times
- **REST API**: Production-ready FastAPI endpoints

## 🛠️ Tech Stack
- **Framework**: FastAPI
- **Embeddings**: Sentence-BERT (all-MiniLM-L6-v2)
- **Vector Search**: FAISS
- **Data Processing**: Pandas, NumPy

## 📦 Installation

```bash
git clone https://github.com/YOUR_USERNAME/shl-assessment-recommender.git
cd shl-assessment-recommender
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
