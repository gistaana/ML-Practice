"""PDF text extraction and chunking service."""
import os
import pdfplumber
from typing import List, Dict, Optional
from pathlib import Path
from app.config import settings


class PDFProcessor:
    """Handles PDF text extraction and chunking."""
    
    def __init__(self):
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
        # Ensure upload directory exists
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    
    def extract_text(self, file_path: str) -> Dict[str, any]:
        """
        Extract text from PDF with page awareness.
        
        Returns:
            dict with 'text', 'pages', 'total_pages', and 'page_texts'
        """
        text_parts = []
        page_texts = {}
        total_pages = 0
        
        with pdfplumber.open(file_path) as pdf:
            total_pages = len(pdf.pages)
            
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    page_texts[page_num] = page_text
                    text_parts.append(f"--- Page {page_num} ---\n{page_text}\n")
        
        full_text = "\n".join(text_parts)
        
        return {
            "text": full_text,
            "pages": page_texts,
            "total_pages": total_pages,
            "full_text": full_text
        }
    
    def chunk_text(
        self, 
        text: str, 
        page_texts: Dict[int, str],
        document_id: Optional[int] = None
    ) -> List[Dict[str, any]]:
        """
        Chunk text with metadata preservation.
        
        Args:
            text: Full document text
            page_texts: Dict mapping page numbers to page text
            document_id: Optional document ID for reference
        
        Returns:
            List of chunk dictionaries with text and metadata
        """
        chunks = []
        chunk_index = 0
        start = 0
        
        # Split by paragraphs first for better semantic boundaries
        paragraphs = text.split('\n\n')
        current_chunk = []
        current_length = 0
        current_page = 1
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_length = len(para)
            
            # If adding this paragraph would exceed chunk size, finalize current chunk
            if current_length + para_length > self.chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append(self._create_chunk_dict(
                    chunk_text, chunk_index, current_page, start, start + len(chunk_text)
                ))
                chunk_index += 1
                
                # Start new chunk with overlap
                overlap_text = chunk_text[-self.chunk_overlap:] if len(chunk_text) > self.chunk_overlap else chunk_text
                current_chunk = [overlap_text, para]
                current_length = len(overlap_text) + para_length
                start += len(chunk_text) - len(overlap_text)
            else:
                current_chunk.append(para)
                current_length += para_length
            
            # Update page number based on text position
            # This is approximate - could be improved with more sophisticated tracking
            if '--- Page ' in para:
                try:
                    page_num_str = para.split('--- Page ')[1].split(' ---')[0]
                    current_page = int(page_num_str)
                except:
                    pass
        
        # Add final chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append(self._create_chunk_dict(
                chunk_text, chunk_index, current_page, start, start + len(chunk_text)
            ))
        
        return chunks
    
    def _create_chunk_dict(
        self, 
        text: str, 
        chunk_index: int, 
        page_number: int,
        start_char: int,
        end_char: int
    ) -> Dict[str, any]:
        """Create a chunk dictionary with metadata."""
        return {
            "chunk_text": text,
            "chunk_index": chunk_index,
            "page_number": page_number,
            "start_char": start_char,
            "end_char": end_char
        }
    
    def process_pdf(self, file_path: str, document_id: Optional[int] = None) -> Dict[str, any]:
        """
        Complete PDF processing: extract and chunk.
        
        Returns:
            dict with 'extracted_data' and 'chunks'
        """
        extracted_data = self.extract_text(file_path)
        chunks = self.chunk_text(
            extracted_data["full_text"],
            extracted_data["pages"],
            document_id
        )
        
        return {
            "extracted_data": extracted_data,
            "chunks": chunks
        }
