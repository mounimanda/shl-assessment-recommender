import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import uvicorn
import re

# ============================================
# Recommendation Engine
# ============================================

class SHLRecommendationEngine:
    def __init__(self, csv_path='shl_assessments.csv'):
        self.df = pd.read_csv(csv_path)
        self.df['combined_text'] = self.df.apply(
            lambda row: f"{row['assessment']} {row['skills']} {row['description']}", axis=1
        )
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = self.model.encode(self.df['combined_text'].tolist())
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings.astype('float32'))
        print(f"✅ Loaded {len(self.df)} assessments")
    
    def extract_features(self, query):
        features = {'duration': None, 'skills': []}
        duration_match = re.search(r'(\d+)\s*(?:min|minute)', query.lower())
        if duration_match:
            features['duration'] = int(duration_match.group(1))
        skills_list = ['python', 'java', 'javascript', 'sql', 'leadership', 'communication', 'teamwork']
        for skill in skills_list:
            if skill in query.lower():
                features['skills'].append(skill)
        return features
    
    def recommend(self, query, k=5):
        query_vec = self.model.encode([query])
        faiss.normalize_L2(query_vec)
        scores, indices = self.index.search(query_vec.astype('float32'), k)
        results = self.df.iloc[indices[0]].copy()
        results['final_score'] = scores[0]
        return results[['assessment', 'skills', 'description', 'final_score']]

# Initialize engine
engine = SHLRecommendationEngine()

# ============================================
# FastAPI App
# ============================================

app = FastAPI(title="SHL Assessment Recommender")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Assessment(BaseModel):
    name: str
    skills: str
    description: str
    relevance_score: float

class RecommendationResponse(BaseModel):
    query: str
    recommendations: List[Assessment]
    features: Dict

@app.get("/")
async def root():
    return {"message": "SHL Assessment Recommendation API"}

@app.get("/health")
async def health():
    return {"status": "healthy", "assessments": len(engine.df)}

@app.get("/recommend", response_model=RecommendationResponse)
async def recommend(
    query: str = Query(...),
    k: int = Query(5, ge=1, le=10)
):
    results = engine.recommend(query, k=k)
    features = engine.extract_features(query)
    
    recommendations = []
    for _, row in results.iterrows():
        recommendations.append(Assessment(
            name=row['assessment'],
            skills=row['skills'],
            description=row['description'],
            relevance_score=float(row['final_score'])
        ))
    
    return RecommendationResponse(
        query=query,
        recommendations=recommendations,
        features=features
    )