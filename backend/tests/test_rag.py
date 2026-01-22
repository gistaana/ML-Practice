"""Tests for RAG service."""
import pytest
from app.services.rag_service import RAGService


def test_rag_service_initialization():
    """Test RAG service can be initialized."""
    rag_service = RAGService()
    assert rag_service is not None
    assert rag_service.vector_store is not None


def test_retrieve_relevant_regulations():
    """Test regulation retrieval."""
    rag_service = RAGService()
    
    # Test query
    query = "insider trading disclosure requirements"
    
    results = rag_service.retrieve_relevant_regulations(
        query,
        regulation_domain="SEC",
        top_k=3
    )
    
    # Should return results (if regulations are loaded)
    assert isinstance(results, list)
    assert all("text" in r for r in results)
    assert all("similarity" in r for r in results)


def test_get_regulation_context():
    """Test formatted regulation context generation."""
    rag_service = RAGService()
    
    query = "data processing consent"
    context = rag_service.get_regulation_context(query, regulation_domain="GDPR")
    
    assert isinstance(context, str)
    assert len(context) > 0
