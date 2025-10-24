"""
Hybrid Search: Combines Vector Search (semantic) + BM25 (keyword)
For better retrieval on WhatsApp data with names, dates, exact phrases
"""

from rank_bm25 import BM25Okapi
from typing import List, Dict, Tuple
import numpy as np
from langchain_core.documents import Document
import re


class HybridSearcher:
    """
    Combines semantic vector search with keyword-based BM25 search
    Especially useful for WhatsApp where exact names/dates matter
    """
    
    def __init__(self, documents: List[Document] = None):
        self.documents = documents or []
        self.bm25 = None
        self.tokenized_corpus = []
        
        if documents:
            self._initialize_bm25()
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25
        Preserves @mentions, hashtags, and handles multilingual content
        """
        # Convert to lowercase
        text = text.lower()
        
        # Preserve special tokens
        text = re.sub(r'(@\w+)', r' \1 ', text)  # @mentions
        text = re.sub(r'(#\w+)', r' \1 ', text)  # #hashtags
        text = re.sub(r'(\d{1,2}:\d{2})', r' \1 ', text)  # times
        
        # Split on whitespace and punctuation
        tokens = re.findall(r'\b\w+\b|[@#]\w+', text)
        
        return tokens
    
    def _initialize_bm25(self):
        """Initialize BM25 index with documents"""
        print(f"🔍 Initializing BM25 index with {len(self.documents)} documents...")
        
        # Tokenize all documents
        self.tokenized_corpus = [
            self._tokenize(doc.page_content) 
            for doc in self.documents
        ]
        
        # Create BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        print(f"✓ BM25 index ready with {len(self.tokenized_corpus)} documents")
    
    def add_documents(self, documents: List[Document]):
        """Add new documents to the index"""
        self.documents.extend(documents)
        self._initialize_bm25()
    
    def search_bm25(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """
        Perform BM25 keyword search
        Returns: List of (Document, score) tuples
        """
        if self.bm25 is None:
            return []
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top K indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Return documents with scores
        results = [
            (self.documents[idx], float(scores[idx]))
            for idx in top_indices
            if scores[idx] > 0  # Only return non-zero scores
        ]
        
        return results
    
    def hybrid_search(
    self,
    query: str,
    vector_results: List[Tuple[Document, float]],
    top_k: int = 5,
    use_rrf: bool = True,
    k: int = 60
) -> List[Tuple[Document, float]]:
        """Hybrid search with RRF or weighted fusion"""
        
        bm25_results = self.search_bm25(query, top_k=top_k * 2)
        
        if use_rrf:
            return self._rrf_fusion(vector_results, bm25_results, k, top_k)
        else:
            # Keep old weighted sum as fallback
            return self._weighted_fusion(vector_results, bm25_results, 0.7, 0.3, top_k)

    def _rrf_fusion(
        self,
        vector_results: List[Tuple[Document, float]],
        bm25_results: List[Tuple[Document, float]],
        k: int = 60,
        top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        """Reciprocal Rank Fusion"""
        doc_scores = {}
        doc_map = {}
        
        for rank, (doc, _) in enumerate(vector_results):
            doc_id = doc.metadata.get('doc_id', id(doc))
            doc_map[doc_id] = doc
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + 1/(k + rank + 1)
        
        for rank, (doc, _) in enumerate(bm25_results):
            doc_id = doc.metadata.get('doc_id', id(doc))
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + 1/(k + rank + 1)
        
        ranked = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        return [(doc_map[doc_id], score) for doc_id, score in ranked[:top_k]]

        
    def explain_results(
        self,
        query: str,
        hybrid_results: List[Tuple[Document, float]],
        vector_results: List[Tuple[Document, float]]
    ) -> str:
        """
        Generate explanation of why results were ranked this way
        Useful for debugging and understanding retrieval
        """
        explanation = []
        explanation.append("🔍 Search Results Explanation:")
        explanation.append(f"Query: '{query}'")
        explanation.append("")
        
        for i, (doc, score) in enumerate(hybrid_results[:3], 1):
            contact = doc.metadata.get('contact_name', 'Unknown')
            msg_count = doc.metadata.get('message_count', 0)
            
            explanation.append(f"Result #{i} (Score: {score:.3f}):")
            explanation.append(f"  Contact: {contact}")
            explanation.append(f"  Messages: {msg_count}")
            
            # Check if it appeared in vector results
            vec_found = any(
                d.metadata.get('doc_id') == doc.metadata.get('doc_id')
                for d, _ in vector_results[:5]
            )
            
            if vec_found:
                explanation.append(f"  ✓ Found by: Both vector & keyword search")
            else:
                explanation.append(f"  ✓ Found by: Keyword search (BM25)")
            
            explanation.append("")
        
        return "\n".join(explanation)


# Utility function for easy integration
def create_hybrid_searcher(documents: List[Document]) -> HybridSearcher:
    """Factory function to create hybrid searcher"""
    return HybridSearcher(documents)