import hashlib
import pickle
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List

class RAGCache:
    """Simple file-based cache"""
    
    def __init__(self, cache_dir: Optional[str] = None):
        # Default to a safe, writable folder in the user's home directory
        default_path = Path.home() / "justchat_cache"
        self.cache_dir = Path(cache_dir or default_path)
        self.embedding_dir = self.cache_dir / "embeddings"
        self.query_dir = self.cache_dir / "queries"

        # Create directories safely
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_dir.mkdir(parents=True, exist_ok=True)
        self.query_dir.mkdir(parents=True, exist_ok=True)

    
    def _hash(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()
    
    def get_embedding(self, text: str) -> Optional[List[float]]:
        cache_file = self.embedding_dir / f"{self._hash(text)}.pkl"
        if cache_file.exists():
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        return None
    
    def set_embedding(self, text: str, embedding: List[float]):
        cache_file = self.embedding_dir / f"{self._hash(text)}.pkl"
        with open(cache_file, 'wb') as f:
            pickle.dump(embedding, f)
    
    def get_query_result(self, query: str, ttl: int = 3600) -> Optional[dict]:
        cache_file = self.query_dir / f"{self._hash(query)}.pkl"
        
        if not cache_file.exists():
            return None
        
        file_time = datetime.fromtimestamp(cache_file.stat().st_mtime)
        if datetime.now() - file_time > timedelta(seconds=ttl):
            cache_file.unlink()
            return None
        
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    
    def set_query_result(self, query: str, result: dict):
        cache_file = self.query_dir / f"{self._hash(query)}.pkl"
        with open(cache_file, 'wb') as f:
            pickle.dump(result, f)