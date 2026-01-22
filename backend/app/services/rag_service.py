"""RAG (Retrieval-Augmented Generation) service."""
from typing import List, Dict, Optional
from app.services.vector_store import VectorStore
from app.core.database import get_db
from app.models.database import Regulation, RegulationChunk
from sqlalchemy.orm import Session
from app.config import settings


class RAGService:
    """Orchestrates RAG retrieval for compliance review."""
    
    def __init__(self):
        self.vector_store = VectorStore()
    
    def retrieve_relevant_regulations(
        self,
        query_text: str,
        regulation_domain: Optional[str] = None,
        regulation_id: Optional[int] = None,
        top_k: int = 5,
        min_similarity: Optional[float] = None
    ) -> List[Dict]:
        """
        Retrieve relevant regulation chunks for a document chunk.
        
        Args:
            query_text: Document chunk text to match against
            regulation_domain: Optional domain filter (e.g., "SEC", "GDPR")
            regulation_id: Optional specific regulation ID
            top_k: Number of results to return
            min_similarity: Minimum similarity threshold
        
        Returns:
            List of relevant regulation chunks with metadata
        """
        # Build filter
        filter_dict = {}
        if regulation_domain:
            filter_dict["domain"] = regulation_domain
        if regulation_id:
            filter_dict["regulation_id"] = regulation_id
        
        filter_dict = filter_dict if filter_dict else None
        
        # Use configured min similarity if not provided
        if min_similarity is None:
            min_similarity = settings.MIN_RAG_SIMILARITY
        
        # Search vector store
        results = self.vector_store.search(
            query_text=query_text,
            n_results=top_k,
            filter_dict=filter_dict,
            min_similarity=min_similarity
        )
        
        return results
    
    def get_regulation_context(
        self,
        document_chunk_text: str,
        regulation_domain: Optional[str] = None,
        regulation_id: Optional[int] = None,
        db: Session = None
    ) -> str:
        """
        Get formatted regulation context for LLM prompt.
        
        Returns:
            Formatted string with relevant regulation sections
        """
        results = self.retrieve_relevant_regulations(
            document_chunk_text,
            regulation_domain,
            regulation_id
        )
        
        if not results:
            return "No relevant regulations found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            metadata = result['metadata']
            regulation_name = metadata.get('regulation_name', 'Unknown')
            section = metadata.get('section', '')
            similarity = result['similarity']
            
            context_parts.append(
                f"[Regulation {i}]: {regulation_name}"
            )
            if section:
                context_parts[-1] += f" - {section}"
            context_parts[-1] += f" (Relevance: {similarity:.2f})\n"
            context_parts[-1] += f"{result['text']}\n"
        
        return "\n".join(context_parts)
    
    def batch_retrieve(
        self,
        document_chunks: List[str],
        regulation_domain: Optional[str] = None,
        regulation_id: Optional[int] = None
    ) -> List[List[Dict]]:
        """
        Retrieve regulations for multiple document chunks.
        
        Returns:
            List of lists, where each inner list contains results for one chunk
        """
        all_results = []
        for chunk_text in document_chunks:
            results = self.retrieve_relevant_regulations(
                chunk_text,
                regulation_domain,
                regulation_id
            )
            all_results.append(results)
        
        return all_results
