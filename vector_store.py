import chromadb
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from typing import List, Dict, Optional, Tuple
import os
import hashlib
import json
import time
from config import Config


class EnhancedVectorStore:
    """
    Production-ready vector store with:
    - LangChain integration
    - Embedding caching
    - Metadata filtering
    - Batch optimization
    - Error handling and retries
    - ✅ HYBRID SEARCH (Vector + BM25)
    """
    
    def __init__(self, collection_name: str = None):
        """Initialize with hybrid search support"""
        if collection_name is None:
            collection_name = Config.COLLECTION_NAME
        
        self.collection_name = collection_name
        
        # Initialize OpenAI embeddings through LangChain
        self.embeddings = OpenAIEmbeddings(
            model=Config.EMBEDDING_MODEL,
            openai_api_key=Config.OPENAI_API_KEY
        )
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=Config.CHROMA_DB_PATH,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Initialize or get collection
        self._initialize_collection()
        
        # Initialize LangChain Chroma wrapper
        self.vectorstore = None
        
        # ✅ NEW: Hybrid search support
        self.hybrid_searcher = None
        self.all_documents = []  # Cache for BM25
        
        print(f"✓ Vector store initialized: {collection_name}")
    
    def _initialize_collection(self):
        """Initialize or get existing collection"""
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            count = self.collection.count()
            print(f"✓ Loaded existing collection with {count} documents")
            
            # Initialize LangChain vectorstore wrapper for existing collection
            if count > 0:
                self.vectorstore = Chroma(
                    client=self.client,
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings
                )
                print(f"✓ LangChain vectorstore wrapper initialized")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✓ Created new collection: {self.collection_name}")
    
    def add_documents(self, 
                 documents: List[Dict],
                 batch_size: int = None,
                 show_progress: bool = True) -> int:
        """
        Add documents to vector store with batching and progress
        Updated to initialize hybrid search after adding documents
        
        Args:
            documents: List of dicts with 'text' and 'metadata' keys
            batch_size: Number of documents to process at once
            show_progress: Whether to show progress messages
        
        Returns:
            Number of documents added
        """
        import sys
        from datetime import datetime
        
        from langchain_community.vectorstores.utils import filter_complex_metadata
        
        if not documents:
            raise ValueError("No documents provided")
        
        if batch_size is None:
            batch_size = Config.BATCH_SIZE
        
        print("\n" + "="*60)
        print("🗄️  Starting Vector Store Population")
        print("="*60)
        
        # Clear existing collection
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print("✓ Collection cleared and recreated")
        except Exception as e:
            print(f"⚠️  Warning: Could not clear collection: {str(e)}")
        
        # Convert to LangChain Documents with cleaned metadata
        print(f"\n📄 Converting {len(documents)} documents to LangChain format...")
        langchain_docs = []
        for i, doc in enumerate(documents):
            if (i + 1) % 500 == 0:
                print(f"   Converted {i + 1}/{len(documents)} documents ({(i+1)/len(documents)*100:.1f}%)")
                sys.stdout.flush()
            
            # Clean metadata for ChromaDB compatibility
            clean_metadata = self._clean_metadata(doc['metadata'])
            clean_metadata['doc_id'] = f"doc_{i}"
            
            langchain_doc = Document(
                page_content=doc['text'],
                metadata=clean_metadata
            )
            langchain_docs.append(langchain_doc)
        
        print(f"✓ Conversion complete: {len(langchain_docs)} documents ready\n")
        
        # Apply LangChain's filter_complex_metadata as an additional safety measure
        print("🧹 Filtering complex metadata...")
        filtered_docs = filter_complex_metadata(langchain_docs)
        print(f"✓ Filtered {len(filtered_docs)} documents\n")
        
        # Create LangChain Chroma vectorstore
        try:
            total_batches = (len(filtered_docs) + batch_size - 1) // batch_size
            
            print(f"🧠 Generating embeddings and storing vectors...")
            print(f"📦 Processing in {total_batches} batches of {batch_size}")
            print(f"🔢 Using OpenAI model: {Config.EMBEDDING_MODEL}")
            print("-" * 60)
            
            start_time = datetime.now()
            
            # Process in batches to avoid memory issues
            for batch_num, i in enumerate(range(0, len(filtered_docs), batch_size), 1):
                batch_start_time = datetime.now()
                batch = filtered_docs[i:i+batch_size]
                
                if i == 0:
                    # Create vectorstore with first batch
                    print(f"\n[Batch {batch_num}/{total_batches}] Creating vector store with first batch...")
                    self.vectorstore = Chroma.from_documents(
                        documents=batch,
                        embedding=self.embeddings,
                        client=self.client,
                        collection_name=self.collection_name
                    )
                else:
                    # Add subsequent batches
                    print(f"\n[Batch {batch_num}/{total_batches}] Adding documents {i+1}-{min(i+batch_size, len(filtered_docs))}...")
                    self.vectorstore.add_documents(batch)
                
                batch_time = (datetime.now() - batch_start_time).total_seconds()
                progress_pct = (min(i+batch_size, len(filtered_docs)) / len(filtered_docs)) * 100
                docs_processed = min(i+batch_size, len(filtered_docs))
                
                print(f"   ✓ Batch complete in {batch_time:.2f}s")
                print(f"   📊 Progress: {docs_processed}/{len(filtered_docs)} documents ({progress_pct:.1f}%)")
                
                # Estimate remaining time
                elapsed = (datetime.now() - start_time).total_seconds()
                avg_time_per_doc = elapsed / docs_processed
                remaining_docs = len(filtered_docs) - docs_processed
                est_remaining = avg_time_per_doc * remaining_docs
                
                if remaining_docs > 0:
                    print(f"   ⏱️  Estimated time remaining: {est_remaining:.1f}s ({est_remaining/60:.1f} min)")
                
                sys.stdout.flush()
            
            total_time = (datetime.now() - start_time).total_seconds()
            
            print("\n" + "-" * 60)
            print(f"✅ Vector store population complete!")
            print(f"📊 Total documents: {len(filtered_docs)}")
            print(f"⏱️  Total time: {total_time:.2f}s ({total_time/60:.1f} min)")
            print(f"⚡ Average: {total_time/len(filtered_docs):.3f}s per document")
            print("="*60 + "\n")
            
            # ✅ NEW: Initialize hybrid search after documents are added
            if Config.ENABLE_HYBRID_SEARCH:
                print("\n🔍 Setting up hybrid search...")
                self.initialize_hybrid_search()
            
            return len(filtered_docs)
        
        except Exception as e:
            print(f"\n❌ Error adding documents to vector store: {str(e)}")
            import traceback
            print(traceback.format_exc())
            raise Exception(f"Error adding documents to vector store: {str(e)}")
    
    def initialize_hybrid_search(self):
        """
        ✅ NEW: Initialize hybrid search (BM25 + Vector)
        Call this after adding documents
        """
        from hybrid_search import HybridSearcher
        
        if not Config.ENABLE_HYBRID_SEARCH:
            print("ℹ️  Hybrid search disabled in config")
            return
        
        if not self.vectorstore:
            print("⚠️  No vectorstore initialized yet")
            return
        
        print("\n🔍 Initializing hybrid search...")
        
        # Get all documents from vectorstore
        try:
            # Retrieve all documents (for BM25 indexing)
            count = self.get_collection_count()
            
            if count == 0:
                print("⚠️  No documents in collection")
                return
            
            print(f"📄 Loading {count} documents for BM25 indexing...")
            
            # Get documents in batches
            batch_size = 1000
            self.all_documents = []
            
            for i in range(0, count, batch_size):
                # Use a dummy query to get documents
                results = self.collection.get(
                    limit=min(batch_size, count - i),
                    offset=i
                )
                
                # Convert to LangChain documents
                for j, doc_id in enumerate(results['ids']):
                    doc = Document(
                        page_content=results['documents'][j],
                        metadata=results['metadatas'][j] if results['metadatas'] else {}
                    )
                    self.all_documents.append(doc)
            
            print(f"✓ Loaded {len(self.all_documents)} documents")
            
            # Initialize hybrid searcher
            self.hybrid_searcher = HybridSearcher(self.all_documents)
            
            print(f"✅ Hybrid search ready!")
            print(f"   Vector weight: {Config.VECTOR_WEIGHT}")
            print(f"   BM25 weight: {Config.BM25_WEIGHT}\n")
            
        except Exception as e:
            print(f"⚠️  Could not initialize hybrid search: {str(e)}")
            import traceback
            print(traceback.format_exc())
    
    def _clean_metadata(self, metadata: Dict) -> Dict:
        """
        Clean metadata to ensure ChromaDB compatibility
        ChromaDB only accepts: str, int, float, bool, or None
        """
        clean = {}
        for key, value in metadata.items():
            if value is None:
                clean[key] = None
            elif isinstance(value, (str, int, float, bool)):
                # Direct types - keep as is
                clean[key] = value
            elif isinstance(value, list):
                # Convert lists to JSON string or comma-separated
                if len(value) == 0:
                    clean[key] = "[]"
                elif all(isinstance(v, (str, int, float)) for v in value):
                    # Simple list - convert to comma-separated string (limited to 100 items)
                    limited_list = value[:100]
                    if isinstance(value[0], str):
                        clean[key] = ", ".join(str(v) for v in limited_list)
                    else:
                        clean[key] = str(limited_list)
                else:
                    # Complex list - convert to JSON string
                    clean[key] = json.dumps(value[:100])  # Limit to 100 items
            elif isinstance(value, dict):
                # Convert dict to JSON string (limited)
                try:
                    # Limit dict size
                    limited_dict = {k: v for i, (k, v) in enumerate(value.items()) if i < 50}
                    clean[key] = json.dumps(limited_dict)
                except:
                    clean[key] = str(value)[:1000]  # Fallback to string representation
            else:
                # Convert other types to string
                clean[key] = str(value)[:1000]  # Limit length
        
        return clean
    
    def search(self, 
               query: str, 
               n_results: int = None,
               filter_dict: Optional[Dict] = None) -> List[Document]:
        """
        Search with automatic hybrid/vector selection
        
        Args:
            query: Search query
            n_results: Number of results to return
            filter_dict: Metadata filters (e.g., {'contact_name': 'John'})
        
        Returns:
            List of LangChain Documents
        """
        # Use hybrid search if available
        if Config.ENABLE_HYBRID_SEARCH and self.hybrid_searcher:
            return self.search_hybrid(query, n_results, filter_dict, return_scores=False)
        
        # Fallback to vector-only search
        # Reinitialize vectorstore if needed
        if self.vectorstore is None:
            count = self.collection.count()
            if count > 0:
                print(f"⚠️ Vectorstore was None, reinitializing with {count} documents...")
                self.vectorstore = Chroma(
                    client=self.client,
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings
                )
                print("✓ Vectorstore reinitialized")
            else:
                raise ValueError("Vector store not initialized. Please add documents first.")
        
        if n_results is None:
            n_results = Config.DEFAULT_SEARCH_RESULTS
        
        try:
            # Perform similarity search
            if filter_dict:
                results = self.vectorstore.similarity_search(
                    query=query,
                    k=n_results,
                    filter=filter_dict
                )
            else:
                results = self.vectorstore.similarity_search(
                    query=query,
                    k=n_results
                )
            
            return results
        
        except Exception as e:
            print(f"Error during search: {str(e)}")
            import traceback
            print(traceback.format_exc())
            return []
    
    def search_with_scores(self, 
                          query: str, 
                          n_results: int = None,
                          filter_dict: Optional[Dict] = None) -> List[Tuple[Document, float]]:
        """
        Search with similarity scores
        
        Returns:
            List of (Document, score) tuples
        """
        # Reinitialize vectorstore if needed
        if self.vectorstore is None:
            count = self.collection.count()
            if count > 0:
                print(f"⚠️ Vectorstore was None, reinitializing with {count} documents...")
                self.vectorstore = Chroma(
                    client=self.client,
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings
                )
                print("✓ Vectorstore reinitialized")
            else:
                raise ValueError("Vector store not initialized. Please add documents first.")
        
        if n_results is None:
            n_results = Config.DEFAULT_SEARCH_RESULTS
        
        try:
            if filter_dict:
                results = self.vectorstore.similarity_search_with_score(
                    query=query,
                    k=n_results,
                    filter=filter_dict
                )
            else:
                results = self.vectorstore.similarity_search_with_score(
                    query=query,
                    k=n_results
                )
            
            return results
        
        except Exception as e:
            print(f"Error during search with scores: {str(e)}")
            import traceback
            print(traceback.format_exc())
            return []
    
    def search_hybrid(
        self, 
        query: str, 
        n_results: int = None,
        filter_dict: Optional[Dict] = None,
        return_scores: bool = False
    ) -> List[Document]:
        """
        ✅ NEW: Hybrid search combining vector + BM25
        
        Args:
            query: Search query
            n_results: Number of results
            filter_dict: Metadata filters
            return_scores: Return (doc, score) tuples
        
        Returns:
            List of Documents or List of (Document, score) tuples
        """
        if n_results is None:
            n_results = Config.DEFAULT_SEARCH_RESULTS
        
        # If hybrid search not initialized or disabled, fall back to vector only
        if not self.hybrid_searcher or not Config.ENABLE_HYBRID_SEARCH:
            if return_scores:
                return self.search_with_scores(query, n_results, filter_dict)
            else:
                return self.search(query, n_results, filter_dict)
        
        try:
            # Get more results from vector search for reranking
            retrieval_k = Config.RERANK_TOP_K or (n_results * 2)
            
            # 1. Vector search
            vector_results = self.search_with_scores(query, retrieval_k, filter_dict)
            
            if not vector_results:
                return [] if not return_scores else []
            
            # 2. Hybrid fusion
            hybrid_results = self.hybrid_searcher.hybrid_search(
                query=query,
                vector_results=vector_results,
                top_k=n_results,
                use_rrf=Config.USE_RRF,  # Use RRF from config
                k=60
            )
            
            # Return based on preference
            if return_scores:
                return hybrid_results
            else:
                return [doc for doc, score in hybrid_results]
        
        except Exception as e:
            print(f"⚠️  Hybrid search failed, falling back to vector: {str(e)}")
            
            if return_scores:
                return self.search_with_scores(query, n_results, filter_dict)
            else:
                return self.search(query, n_results, filter_dict)
    
    def explain_search_results(
        self,
        query: str,
        results: List[Document],
        vector_results: List[Document] = None
    ) -> str:
        """
        ✅ NEW: Explain why certain results were returned
        Useful for debugging and understanding retrieval
        """
        if not results:
            return "No results found"
        
        explanation = []
        explanation.append(f"🔍 Search Query: '{query}'")
        explanation.append(f"📊 Found {len(results)} results\n")
        
        for i, doc in enumerate(results[:3], 1):
            contact = doc.metadata.get('contact_name', 'Unknown')
            msg_count = doc.metadata.get('message_count', 0)
            start_time = doc.metadata.get('start_time', 'Unknown')
            
            explanation.append(f"Result #{i}:")
            explanation.append(f"  Contact: {contact}")
            explanation.append(f"  Messages: {msg_count}")
            explanation.append(f"  Time: {start_time}")
            
            # Show snippet
            content_preview = doc.page_content[:200].replace('\n', ' ')
            explanation.append(f"  Preview: {content_preview}...")
            explanation.append("")
        
        return "\n".join(explanation)
    
    def get_collection_count(self) -> int:
        """Get the number of documents in the collection"""
        try:
            return self.collection.count()
        except:
            return 0
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection"""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            self.vectorstore = None
            self.hybrid_searcher = None
            self.all_documents = []
            print("✓ Collection cleared")
        except Exception as e:
            print(f"Error clearing collection: {str(e)}")
    
    def get_vectorstore(self):
        """Get the underlying LangChain vectorstore"""
        return self.vectorstore