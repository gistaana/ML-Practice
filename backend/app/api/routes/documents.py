"""Document management API routes."""
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session
from typing import List
import os
import shutil
from pathlib import Path

from app.core.database import get_db
from app.models.database import Document, Chunk
from app.models.schemas import DocumentResponse, UploadResponse
from app.services.pdf_processor import PDFProcessor
from app.config import settings

router = APIRouter()
pdf_processor = PDFProcessor()


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload a PDF document for compliance review.
    """
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Validate file size
    file_content = await file.read()
    file_size = len(file_content)
    if file_size > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=400, 
            detail=f"File size exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE} bytes"
        )
    
    # Save file
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
    
    # Handle duplicate filenames
    counter = 1
    base_path = Path(file_path)
    while os.path.exists(file_path):
        file_path = base_path.parent / f"{base_path.stem}_{counter}{base_path.suffix}"
        counter += 1
    
    with open(file_path, "wb") as buffer:
        buffer.write(file_content)
    
    # Create document record
    db_document = Document(
        filename=file.filename,
        file_path=str(file_path),
        file_size=file_size
    )
    db.add(db_document)
    db.flush()  # Get the ID
    
    try:
        # Process PDF: extract text and create chunks
        processed = pdf_processor.process_pdf(str(file_path), db_document.id)
        
        # Update document with page count
        db_document.total_pages = processed["extracted_data"]["total_pages"]
        
        # Create chunk records
        for chunk_data in processed["chunks"]:
            db_chunk = Chunk(
                document_id=db_document.id,
                chunk_text=chunk_data["chunk_text"],
                chunk_index=chunk_data["chunk_index"],
                page_number=chunk_data.get("page_number"),
                start_char=chunk_data.get("start_char"),
                end_char=chunk_data.get("end_char")
            )
            db.add(db_chunk)
        
        db_document.processed_at = db_document.processed_at or db_document.uploaded_at
        db.commit()
        db.refresh(db_document)
        
        return UploadResponse(
            document_id=db_document.id,
            filename=db_document.filename,
            message="Document uploaded and processed successfully"
        )
    
    except Exception as e:
        db.rollback()
        # Clean up file on error
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@router.get("/documents", response_model=List[DocumentResponse])
def list_documents(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """List all uploaded documents."""
    documents = db.query(Document).offset(skip).limit(limit).all()
    return documents


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: int,
    db: Session = Depends(get_db)
):
    """Get a specific document by ID."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.get("/documents/{document_id}/chunks", response_model=List[dict])
def get_document_chunks(
    document_id: int,
    db: Session = Depends(get_db)
):
    """Get all chunks for a document."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    chunks = db.query(Chunk).filter(Chunk.document_id == document_id).order_by(Chunk.chunk_index).all()
    return [
        {
            "id": chunk.id,
            "chunk_index": chunk.chunk_index,
            "chunk_text": chunk.chunk_text[:200] + "..." if len(chunk.chunk_text) > 200 else chunk.chunk_text,
            "page_number": chunk.page_number,
            "full_text_length": len(chunk.chunk_text)
        }
        for chunk in chunks
    ]
