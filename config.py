# import os
# from dotenv import load_dotenv
# from typing import Dict, Any

# load_dotenv()


# class Config:
#     """Centralized configuration management"""
    
#     # OpenAI Settings
#     OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    
#     # ✅ OPTIMIZED FOR WHATSAPP: Use large embedding model for better multilingual performance
#     EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-large')
    
#     # ✅ OPTIMIZED: Use GPT-4o for best performance with multilingual content
#     LLM_MODEL = os.getenv('LLM_MODEL', 'gpt-4o')
#     LLM_TEMPERATURE = float(os.getenv('LLM_TEMPERATURE', '0.3'))
    
#     # Vector Store Settings
#     CHROMA_DB_PATH = os.getenv('CHROMA_DB_PATH', './chroma_db')
#     COLLECTION_NAME = os.getenv('COLLECTION_NAME', 'whatsapp_chats')
    
#     # Cache Settings
#     ENABLE_CACHING = os.getenv('ENABLE_CACHING', 'true').lower() == 'true'
#     CACHE_DIR = os.getenv('CACHE_DIR', './cache')
    
#     # ✅ OPTIMIZED FOR WHATSAPP: Adjusted for conversational data
#     CONVERSATION_TIME_GAP = 60  # minutes - good for WhatsApp patterns
#     MAX_MESSAGES_PER_CHUNK = 15  # optimal for context window
#     BATCH_SIZE = 50  # smaller batches for large embeddings
    
#     # Search Settings
#     DEFAULT_SEARCH_RESULTS = 5
#     MAX_SEARCH_RESULTS = 10
    
#     # ✅ NEW: Embedding dimensions (for reference)
#     EMBEDDING_DIMENSIONS = 3072  # for text-embedding-3-large
    
#     @classmethod
#     def validate(cls):
#         """Validate required configurations"""
#         if not cls.OPENAI_API_KEY:
#             raise ValueError("OPENAI_API_KEY not found in environment variables")
        
#         # Create directories if they don't exist
#         os.makedirs(cls.CHROMA_DB_PATH, exist_ok=True)
#         if cls.ENABLE_CACHING:
#             os.makedirs(cls.CACHE_DIR, exist_ok=True)
    
#     @classmethod
#     def get_all(cls) -> Dict[str, Any]:
#         """Get all configuration as dictionary"""
#         return {
#             'openai_api_key': cls.OPENAI_API_KEY[:10] + '...' if cls.OPENAI_API_KEY else None,
#             'embedding_model': cls.EMBEDDING_MODEL,
#             'embedding_dimensions': cls.EMBEDDING_DIMENSIONS,
#             'llm_model': cls.LLM_MODEL,
#             'llm_temperature': cls.LLM_TEMPERATURE,
#             'chroma_db_path': cls.CHROMA_DB_PATH,
#             'collection_name': cls.COLLECTION_NAME,
#             'enable_caching': cls.ENABLE_CACHING
#         }


# # Validate on import
# Config.validate()


import os
from dotenv import load_dotenv
from typing import Dict, Any

load_dotenv()


class Config:
    """Centralized configuration management"""
    
    # OpenAI Settings
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    
    # Embedding & LLM Settings
    EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-large')
    LLM_MODEL = os.getenv('LLM_MODEL', 'gpt-4o')
    LLM_TEMPERATURE = float(os.getenv('LLM_TEMPERATURE', '0.3'))
    
    # Vector Store Settings
    from pathlib import Path
    CHROMA_DB_PATH = os.path.expanduser(os.getenv('CHROMA_DB_PATH', str(Path.home() / "justchat_chroma")))
    COLLECTION_NAME = os.getenv('COLLECTION_NAME', 'whatsapp_chats')
    
    # Cache Settings
    ENABLE_CACHING = os.getenv('ENABLE_CACHING', 'true').lower() == 'true'
    from pathlib import Path
    CACHE_DIR = os.path.expanduser(os.getenv('CACHE_DIR', str(Path.home() / "justchat_cache")))
    
    # ✅ IMPROVED CHUNKING SETTINGS
    CONVERSATION_TIME_GAP = 60  # Base time gap in minutes
    ADAPTIVE_TIME_GAP = True  # Enable adaptive time gaps
    
    # Better chunk sizing
    MIN_CHUNK_SIZE = 3  # Minimum messages per chunk
    MAX_CHUNK_SIZE = 20  # Maximum messages per chunk
    TARGET_CHUNK_SIZE = 12  # Target messages per chunk
    CHUNK_OVERLAP = 2  # Overlap between chunks for context
    
    # ✅ HYBRID SEARCH SETTINGS
    ENABLE_HYBRID_SEARCH = True  # Enable BM25 + Vector search
    VECTOR_WEIGHT = 0.7  # Weight for vector search (0-1)
    BM25_WEIGHT = 0.3  # Weight for keyword search (0-1)
    # NEW: Retrieval settings
    INITIAL_RETRIEVAL_K = 20  # Retrieve more candidates
    FINAL_RESULTS_K = 5       # Return fewer after reranking
    USE_RRF = True            # Use RRF instead of weighted sum
    
    # NEW: Reranking
    ENABLE_RERANKING = True
    RERANKER_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    RERANK_THRESHOLD = 0.3
    
    # NEW: Caching
    EMBEDDING_CACHE_TTL = None  # Never expire
    QUERY_CACHE_TTL = 3600      # 1 hour
    
    # NEW: Answer validation
    ENABLE_FAITHFULNESS_CHECK = True
    MIN_FAITHFULNESS_SCORE = 0.7

    # NEW: Query enhancement  👈 ADD THIS SECTION
    ENABLE_QUERY_REWRITING = False  # Enable query rewriting
    
    # Search Settings
    DEFAULT_SEARCH_RESULTS = 5
    MAX_SEARCH_RESULTS = 10
    RERANK_TOP_K = 10  # Retrieve more, then rerank to top 5
    
    # ✅ EVALUATION SETTINGS
    ENABLE_EVALUATION = True
    EVAL_SAMPLE_SIZE = 50  # Number of queries to evaluate
    EVAL_METRICS = ['precision', 'recall', 'mrr', 'ndcg']
    
    # Batch Processing
    BATCH_SIZE = 50
    
    # Embedding dimensions
    EMBEDDING_DIMENSIONS = 3072
    
    @classmethod
    def validate(cls):
        """Validate required configurations"""
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Validate weights sum to 1
        if cls.ENABLE_HYBRID_SEARCH:
            total_weight = cls.VECTOR_WEIGHT + cls.BM25_WEIGHT
            if abs(total_weight - 1.0) > 0.01:
                raise ValueError(f"Search weights must sum to 1.0, got {total_weight}")
        
        # Create directories if they don't exist
        os.makedirs(cls.CHROMA_DB_PATH, exist_ok=True)
        if cls.ENABLE_CACHING:
            os.makedirs(cls.CACHE_DIR, exist_ok=True)
    
    @classmethod
    def get_all(cls) -> Dict[str, Any]:
        """Get all configuration as dictionary"""
        return {
            'openai_api_key': cls.OPENAI_API_KEY[:10] + '...' if cls.OPENAI_API_KEY else None,
            'embedding_model': cls.EMBEDDING_MODEL,
            'embedding_dimensions': cls.EMBEDDING_DIMENSIONS,
            'llm_model': cls.LLM_MODEL,
            'llm_temperature': cls.LLM_TEMPERATURE,
            'chroma_db_path': cls.CHROMA_DB_PATH,
            'collection_name': cls.COLLECTION_NAME,
            'enable_hybrid_search': cls.ENABLE_HYBRID_SEARCH,
            'enable_evaluation': cls.ENABLE_EVALUATION,
            'adaptive_chunking': cls.ADAPTIVE_TIME_GAP
        }


# Validate on import
Config.validate()