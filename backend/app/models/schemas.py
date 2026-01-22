"""Pydantic schemas for API request/response validation."""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


# Document Schemas
class DocumentBase(BaseModel):
    filename: str
    file_size: int


class DocumentCreate(DocumentBase):
    pass


class DocumentResponse(DocumentBase):
    id: int
    uploaded_at: datetime
    processed_at: Optional[datetime]
    total_pages: Optional[int]
    
    class Config:
        from_attributes = True


# Chunk Schemas
class ChunkResponse(BaseModel):
    id: int
    document_id: int
    chunk_text: str
    chunk_index: int
    page_number: Optional[int]
    
    class Config:
        from_attributes = True


# Regulation Schemas
class RegulationResponse(BaseModel):
    id: int
    name: str
    domain: str
    description: Optional[str]
    
    class Config:
        from_attributes = True


# Review Schemas
class ReviewCreate(BaseModel):
    document_id: int
    regulation_id: Optional[int] = None
    regulation_domain: Optional[str] = None  # If no specific regulation, review against domain


class FindingResponse(BaseModel):
    id: int
    compliance_status: str
    confidence_score: float
    reasoning: str
    relevant_sections: Optional[List[str]]
    risk_level: Optional[str]
    chunk_id: Optional[int]
    
    class Config:
        from_attributes = True


class ReviewResponse(BaseModel):
    id: int
    document_id: int
    regulation_id: Optional[int]
    status: str
    overall_compliance: Optional[str]
    overall_confidence: Optional[float]
    needs_human_review: bool
    created_at: datetime
    completed_at: Optional[datetime]
    findings: List[FindingResponse] = []
    
    class Config:
        from_attributes = True


# Feedback Schemas
class FeedbackCreate(BaseModel):
    finding_id: int
    user_verdict: str = Field(..., pattern="^(correct|incorrect|needs_review)$")
    user_notes: Optional[str] = None


class FeedbackResponse(BaseModel):
    id: int
    finding_id: int
    user_verdict: str
    user_notes: Optional[str]
    created_at: datetime
    
    class Config:
        from_attributes = True


# Upload Response
class UploadResponse(BaseModel):
    document_id: int
    filename: str
    message: str
