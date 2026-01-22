"""Vector store service for embeddings and similarity search."""
import os
from typing import List, Dict, Tuple, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
import numpy as np

from app.config import settings


class VectorStore:
    """Manages embeddings and vector similarity search."""
    
    def __init__(self):
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Initialize ChromaDB
        os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=settings.VECTOR_STORE_PATH,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="regulation_chunks",
            metadata={"hnsw:space": "cosine"}
        )
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return embeddings
    
    def add_documents(
        self,
        texts: List[str],
        metadatas: List[Dict],
        ids: List[str]
    ):
        """
        Add documents to the vector store.
        
        Args:
            texts: List of text chunks
            metadatas: List of metadata dicts (must include regulation_id, chunk_index, etc.)
            ids: List of unique IDs for each document
        """
        embeddings = self.generate_embeddings(texts)
        
        # Convert numpy array to list of lists for ChromaDB
        embeddings_list = embeddings.tolist()
        
        self.collection.add(
            embeddings=embeddings_list,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
    
    def search(
        self,
        query_text: str,
        n_results: int = 5,
        filter_dict: Optional[Dict] = None,
        min_similarity: Optional[float] = None
    ) -> List[Dict]:
        """
        Search for similar regulation chunks.
        
        Args:
            query_text: Query text to search for
            n_results: Number of results to return
            filter_dict: Optional metadata filters
            min_similarity: Minimum similarity score (0-1)
        
        Returns:
            List of dicts with 'text', 'metadata', 'distance', 'similarity'
        """
        query_embedding = self.generate_embeddings([query_text])[0]
        
        # ChromaDB uses distance, not similarity
        # Cosine distance = 1 - cosine similarity
        # So we need to handle min_similarity by adjusting max_distance
        where = filter_dict if filter_dict else None
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where
        )
        
        # Process results
        formatted_results = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                distance = results['distances'][0][i]
                # Convert distance to similarity (cosine distance -> cosine similarity)
                similarity = 1 - distance
                
                if min_similarity is None or similarity >= min_similarity:
                    formatted_results.append({
                        'id': results['ids'][0][i],
                        'text': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': distance,
                        'similarity': similarity
                    })
        
        return formatted_results
    
    def delete_by_regulation(self, regulation_id: int):
        """Delete all chunks for a specific regulation."""
        self.collection.delete(
            where={"regulation_id": regulation_id}
        )
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector store."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "embedding_dim": self.embedding_dim,
            "model": settings.EMBEDDING_MODEL
        }
