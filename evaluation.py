"""
Evaluation metrics for RAG system
Measures retrieval quality and answer relevance
"""

from typing import List, Dict, Tuple
import numpy as np
from datetime import datetime
import json


class RAGEvaluator:
    """
    Evaluates RAG system performance on retrieval and generation
    """
    
    def __init__(self, llm_client=None):
        self.evaluation_history = []
        self.llm = llm_client  # NEW: for faithfulness evaluation

    def precision_at_k(self, retrieved: List[str], relevant: List[str], k: int = 5) -> float:
        """
        Precision@K: What fraction of top K results are relevant?
        
        Args:
            retrieved: List of retrieved document IDs (ordered by rank)
            relevant: List of relevant document IDs (ground truth)
            k: Number of top results to consider
        
        Returns:
            Precision score (0-1)
        """
        if not retrieved or k == 0:
            return 0.0
        
        top_k = retrieved[:k]
        relevant_set = set(relevant)
        
        relevant_in_top_k = sum(1 for doc_id in top_k if doc_id in relevant_set)
        
        return relevant_in_top_k / k
    
    def recall_at_k(self, retrieved: List[str], relevant: List[str], k: int = 5) -> float:
        """
        Recall@K: What fraction of relevant docs are in top K results?
        
        Returns:
            Recall score (0-1)
        """
        if not relevant:
            return 0.0
        
        top_k = set(retrieved[:k])
        relevant_set = set(relevant)
        
        relevant_retrieved = len(top_k & relevant_set)
        
        return relevant_retrieved / len(relevant_set)
    
    def mean_reciprocal_rank(self, retrieved: List[str], relevant: List[str]) -> float:
        """
        MRR: How quickly do we find the first relevant result?
        
        Returns:
            MRR score (0-1), where 1 = first result is relevant
        """
        relevant_set = set(relevant)
        
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant_set:
                return 1.0 / rank
        
        return 0.0
    # NEW METHOD: Add this
    def evaluate_faithfulness(self, query: str, answer: str, contexts: List[str]) -> dict:
        """Check if answer is grounded in contexts"""
        if not self.llm:
            return {'faithfulness_score': 0.5, 'note': 'LLM not configured'}
        
        contexts_text = "\n\n".join([f"[{i+1}] {ctx}" for i, ctx in enumerate(contexts)])
        
        prompt = f"""Is this answer supported by the contexts?

Query: {query}
Contexts: {contexts_text}
Answer: {answer}

Return JSON with:
- faithfulness_score: 0-1 (1=fully supported, 0=hallucinated)
- supported_claims: list of claims supported by contexts
- hallucinated_claims: list of unsupported claims"""

        try:
            response = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            import json
            result = json.loads(response.choices[0].message.content)
            return result
        except Exception as e:
            return {'faithfulness_score': 0.5, 'error': str(e)}
    
    def ndcg_at_k(self, retrieved: List[str], relevant: List[str], k: int = 5) -> float:
        """
        NDCG@K: Normalized Discounted Cumulative Gain
        Measures ranking quality with position-based discounting
        
        Returns:
            NDCG score (0-1)
        """
        if not relevant:
            return 0.0
        
        relevant_set = set(relevant)
        
        # Calculate DCG
        dcg = 0.0
        for i, doc_id in enumerate(retrieved[:k], start=1):
            if doc_id in relevant_set:
                relevance = 1  # Binary relevance
                dcg += relevance / np.log2(i + 1)
        
        # Calculate Ideal DCG (all relevant docs at top)
        ideal_dcg = 0.0
        for i in range(1, min(len(relevant), k) + 1):
            ideal_dcg += 1 / np.log2(i + 1)
        
        if ideal_dcg == 0:
            return 0.0
        
        return dcg / ideal_dcg
    
    def evaluate_retrieval(
        self,
        query: str,
        retrieved_docs: List[str],
        relevant_docs: List[str],
        k: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate retrieval quality with multiple metrics
        
        Args:
            query: The search query
            retrieved_docs: List of retrieved document IDs
            relevant_docs: List of relevant document IDs (ground truth)
            k: Top K to evaluate
        
        Returns:
            Dict with metric scores
        """
        metrics = {
            'query': query,
            'timestamp': datetime.now().isoformat(),
            'precision@5': self.precision_at_k(retrieved_docs, relevant_docs, k=5),
            'recall@5': self.recall_at_k(retrieved_docs, relevant_docs, k=5),
            'mrr': self.mean_reciprocal_rank(retrieved_docs, relevant_docs),
            'ndcg@5': self.ndcg_at_k(retrieved_docs, relevant_docs, k=5),
            'num_retrieved': len(retrieved_docs),
            'num_relevant': len(relevant_docs)
        }
        
        self.evaluation_history.append(metrics)
        
        return metrics
    
    def evaluate_answer_quality(
        self,
        query: str,
        generated_answer: str,
        retrieved_contexts: List[str],
        ground_truth_answer: str = None
    ) -> Dict[str, any]:
        """
        Evaluate answer generation quality
        
        Metrics:
            - Context relevance: Are retrieved contexts useful?
            - Answer faithfulness: Is answer grounded in contexts?
            - Answer relevance: Does answer address the query?
        """
        metrics = {
            'query': query,
            'timestamp': datetime.now().isoformat(),
            'answer_length': len(generated_answer.split()),
            'num_contexts_used': len(retrieved_contexts),
            'contexts_total_length': sum(len(ctx.split()) for ctx in retrieved_contexts)
        }
        
        # Simple heuristics (can be enhanced with LLM-based evaluation)
        
        # 1. Context coverage: Does answer use the contexts?
        answer_lower = generated_answer.lower()
        contexts_text = ' '.join(retrieved_contexts).lower()
        
        # Count how many context words appear in answer
        context_words = set(contexts_text.split())
        answer_words = set(answer_lower.split())
        overlap = len(context_words & answer_words)
        
        metrics['context_overlap_ratio'] = overlap / len(context_words) if context_words else 0
        
        # 2. Answer specificity (not too generic)
        generic_phrases = ['i dont know', 'not sure', 'cannot find', 'no information']
        is_generic = any(phrase in answer_lower for phrase in generic_phrases)
        metrics['is_specific'] = not is_generic
        
        # 3. If ground truth provided, calculate similarity
        if ground_truth_answer:
            gt_words = set(ground_truth_answer.lower().split())
            answer_words = set(answer_lower.split())
            
            if gt_words:
                word_overlap = len(gt_words & answer_words) / len(gt_words)
                metrics['ground_truth_overlap'] = word_overlap
        
        self.evaluation_history.append(metrics)
        
        return metrics
    
    def get_summary_stats(self) -> Dict[str, float]:
        """
        Get summary statistics across all evaluations
        """
        if not self.evaluation_history:
            return {}
        
        # Filter retrieval metrics
        retrieval_evals = [
            e for e in self.evaluation_history 
            if 'precision@5' in e
        ]
        
        if not retrieval_evals:
            return {}
        
        stats = {
            'num_evaluations': len(retrieval_evals),
            'avg_precision@5': np.mean([e['precision@5'] for e in retrieval_evals]),
            'avg_recall@5': np.mean([e['recall@5'] for e in retrieval_evals]),
            'avg_mrr': np.mean([e['mrr'] for e in retrieval_evals]),
            'avg_ndcg@5': np.mean([e['ndcg@5'] for e in retrieval_evals]),
        }
        
        return stats
    
    def print_summary(self):
        """Print evaluation summary to console"""
        stats = self.get_summary_stats()
        
        if not stats:
            print("📊 No evaluations recorded yet")
            return
        
        print("\n" + "="*60)
        print("📊 RAG SYSTEM EVALUATION SUMMARY")
        print("="*60)
        print(f"Total Evaluations: {stats['num_evaluations']}")
        print(f"\nRetrieval Quality:")
        print(f"  Precision@5: {stats['avg_precision@5']:.3f}")
        print(f"  Recall@5:    {stats['avg_recall@5']:.3f}")
        print(f"  MRR:         {stats['avg_mrr']:.3f}")
        print(f"  NDCG@5:      {stats['avg_ndcg@5']:.3f}")
        print("="*60)
        
        # Interpretation
        print("\n💡 Interpretation:")
        if stats['avg_precision@5'] > 0.6:
            print("  ✅ Good precision - Most results are relevant")
        else:
            print("  ⚠️  Low precision - Many irrelevant results")
        
        if stats['avg_recall@5'] > 0.5:
            print("  ✅ Good recall - Finding most relevant docs")
        else:
            print("  ⚠️  Low recall - Missing relevant documents")
        
        if stats['avg_mrr'] > 0.5:
            print("  ✅ Good ranking - Relevant docs appear early")
        else:
            print("  ⚠️  Poor ranking - Relevant docs buried in results")
        
        print()
    
    def save_to_file(self, filepath: str = 'evaluation_results.json'):
        """Save evaluation history to JSON file"""
        with open(filepath, 'w') as f:
            json.dump({
                'evaluation_history': self.evaluation_history,
                'summary_stats': self.get_summary_stats()
            }, f, indent=2)
        
        print(f"✓ Evaluation results saved to {filepath}")
    
    def create_test_set(self, analytics: Dict) -> List[Dict]:
        """
        Auto-generate test queries from analytics
        For measuring system performance
        """
        test_queries = []
        
        # Extract contacts
        overview = analytics.get('overview', {})
        contacts = overview.get('contacts', {})
        
        if contacts:
            top_contacts = list(contacts.keys())[:5]
            
            # Generate queries
            test_queries.extend([
                {
                    'query': f"What did {contact} say?",
                    'expected_contact': contact,
                    'type': 'contact_specific'
                }
                for contact in top_contacts[:3]
            ])
            
            test_queries.extend([
                {
                    'query': "Who sent the most messages?",
                    'expected_contacts': top_contacts,
                    'type': 'ranking'
                },
                {
                    'query': "What were the recent conversations about?",
                    'type': 'temporal'
                },
                {
                    'query': "Show me group chat messages",
                    'expected_chat_type': 'Group',
                    'type': 'filter'
                }
            ])
        
        return test_queries


# Simple usage example
def quick_eval_example():
    """Example of how to use evaluator"""
    evaluator = RAGEvaluator()
    
    # Example retrieval evaluation
    retrieved = ['doc1', 'doc2', 'doc3', 'doc4', 'doc5']
    relevant = ['doc2', 'doc5', 'doc7']
    
    metrics = evaluator.evaluate_retrieval(
        query="Test query",
        retrieved_docs=retrieved,
        relevant_docs=relevant
    )
    
    print(f"Precision@5: {metrics['precision@5']:.2f}")
    print(f"Recall@5: {metrics['recall@5']:.2f}")
    print(f"MRR: {metrics['mrr']:.2f}")
    print(f"NDCG@5: {metrics['ndcg@5']:.2f}")