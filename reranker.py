from sentence_transformers import CrossEncoder
from typing import List, Tuple
from langchain_core.documents import Document

class CrossEncoderReranker:
    """Cross-encoder reranking for better precision"""
    
    def __init__(self, model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5,
        score_threshold: float = 0.0
    ) -> List[Tuple[Document, float]]:
        """Rerank documents by relevance"""
        if not documents:
            return []
        
        pairs = [[query, doc.page_content] for doc in documents]
        scores = self.model.predict(pairs)
        
        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        filtered = [(doc, float(score)) for doc, score in ranked if score >= score_threshold]
        
        return filtered[:top_k]