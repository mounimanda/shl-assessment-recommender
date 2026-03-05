import pandas as pd
import numpy as np
import json

class SHLRecommendationEngine:
    def __init__(self, csv_path='shl_assessments.csv'):
        import pandas as pd
        from sentence_transformers import SentenceTransformer
        import faiss
        
        self.df = pd.read_csv(csv_path)
        self.df['combined_text'] = self.df.apply(
            lambda row: f"{row['assessment']} {row['skills']} {row['description']}", axis=1
        )
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = self.model.encode(self.df['combined_text'].tolist())
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings.astype('float32'))
    
    def recommend(self, query, k=5):
        query_vec = self.model.encode([query])
        faiss.normalize_L2(query_vec)
        scores, indices = self.index.search(query_vec.astype('float32'), k)
        results = self.df.iloc[indices[0]].copy()
        results['score'] = scores[0]
        return results

class RecommendationEvaluator:
    def __init__(self, engine):
        self.engine = engine
        self.test_data = [
            {
                'query': "Hiring Java developers who can collaborate with business teams",
                'relevant': ['Coding Simulation', 'Python Programming Test', 'Teamwork Assessment']
            },
            {
                'query': "Looking for Python, SQL and JavaScript test package",
                'relevant': ['Python Programming Test', 'SQL Skills Test', 'Coding Simulation']
            },
            {
                'query': "Assess communication and teamwork skills",
                'relevant': ['Communication Skills Test', 'Teamwork Assessment', 'Situational Judgement Test']
            }
        ]
    
    def precision_at_k(self, recommended, relevant, k):
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        hits = sum(1 for r in recommended_k if r in relevant_set)
        return hits / k if k > 0 else 0
    
    def recall_at_k(self, recommended, relevant, k):
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        hits = sum(1 for r in recommended_k if r in relevant_set)
        return hits / len(relevant) if relevant else 0
    
    def ndcg_at_k(self, recommended, relevant, k):
        dcg = 0
        idcg = 0
        for i, r in enumerate(recommended[:k]):
            if r in relevant:
                dcg += 1 / np.log2(i + 2)
        for i in range(min(k, len(relevant))):
            idcg += 1 / np.log2(i + 2)
        return dcg / idcg if idcg > 0 else 0
    
    def evaluate(self, k_values=[1, 3, 5]):
        results = {}
        for k in k_values:
            precision_scores = []
            recall_scores = []
            ndcg_scores = []
            for test in self.test_data:
                recs = self.engine.recommend(test['query'], k=k*2)
                recommended = recs['assessment'].tolist()
                precision_scores.append(self.precision_at_k(recommended, test['relevant'], k))
                recall_scores.append(self.recall_at_k(recommended, test['relevant'], k))
                ndcg_scores.append(self.ndcg_at_k(recommended, test['relevant'], k))
            results[f'Precision@{k}'] = np.mean(precision_scores)
            results[f'Recall@{k}'] = np.mean(recall_scores)
            results[f'NDCG@{k}'] = np.mean(ndcg_scores)
        return results

if __name__ == "__main__":
    engine = SHLRecommendationEngine('shl_assessments.csv')
    evaluator = RecommendationEvaluator(engine)
    metrics = evaluator.evaluate()
    print("\n📊 Evaluation Metrics:")
    print(json.dumps(metrics, indent=2))