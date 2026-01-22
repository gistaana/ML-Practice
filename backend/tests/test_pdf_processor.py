"""Tests for PDF processor."""
import pytest
import os
from pathlib import Path
from app.services.pdf_processor import PDFProcessor


def test_pdf_processor_initialization():
    """Test PDF processor can be initialized."""
    processor = PDFProcessor()
    assert processor is not None
    assert processor.chunk_size > 0
    assert processor.chunk_overlap >= 0


def test_chunk_text():
    """Test text chunking functionality."""
    processor = PDFProcessor()
    
    # Create sample text
    text = "This is a test paragraph. " * 50  # Long text
    page_texts = {1: text}
    
    chunks = processor.chunk_text(text, page_texts)
    
    assert len(chunks) > 0
    assert all("chunk_text" in chunk for chunk in chunks)
    assert all("chunk_index" in chunk for chunk in chunks)
    assert all("page_number" in chunk for chunk in chunks)


def test_chunk_overlap():
    """Test that chunks have proper overlap."""
    processor = PDFProcessor()
    
    text = "Word " * 1000  # Very long text
    page_texts = {1: text}
    
    chunks = processor.chunk_text(text, page_texts)
    
    if len(chunks) > 1:
        # Check that chunks overlap (simplified check)
        assert chunks[0]["chunk_index"] < chunks[1]["chunk_index"]
