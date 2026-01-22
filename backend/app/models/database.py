"""SQLAlchemy database models."""
from sqlalchemy import Column, Integer, String, Text, DateTime, Float, Boolean, ForeignKey, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.core.database import Base


class Document(Base):
    """Uploaded document (PDF) metadata."""
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    file_size = Column(Integer)  # in bytes
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now())
    processed_at = Column(DateTime(timezone=True), nullable=True)
    total_pages = Column(Integer, nullable=True)
    
    # Relationships
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    reviews = relationship("Review", back_populates="document", cascade="all, delete-orphan")


class Chunk(Base):
    """Text chunk extracted from a document."""
    __tablename__ = "chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    chunk_text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)  # Order within document
    page_number = Column(Integer, nullable=True)
    start_char = Column(Integer, nullable=True)
    end_char = Column(Integer, nullable=True)
    
    # Relationships
    document = relationship("Document", back_populates="chunks")


class Regulation(Base):
    """Regulation metadata (e.g., SEC Rule 10b-5, GDPR Article 6)."""
    __tablename__ = "regulations"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)  # e.g., "SEC Rule 10b-5"
    domain = Column(String, nullable=False)  # e.g., "SEC", "GDPR", "HIPAA"
    description = Column(Text, nullable=True)
    source_url = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    regulation_chunks = relationship("RegulationChunk", back_populates="regulation", cascade="all, delete-orphan")


class RegulationChunk(Base):
    """Text chunk from a regulation with embedding metadata."""
    __tablename__ = "regulation_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    regulation_id = Column(Integer, ForeignKey("regulations.id"), nullable=False)
    chunk_text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    section = Column(String, nullable=True)  # e.g., "Article 6(1)(a)"
    embedding_id = Column(String, nullable=True)  # ID in vector store
    
    # Relationships
    regulation = relationship("Regulation", back_populates="regulation_chunks")


class Review(Base):
    """Compliance review of a document."""
    __tablename__ = "reviews"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    regulation_id = Column(Integer, ForeignKey("regulations.id"), nullable=True)
    status = Column(String, nullable=False)  # "pending", "completed", "failed"
    overall_compliance = Column(String, nullable=True)  # "compliant", "non_compliant", "partial"
    overall_confidence = Column(Float, nullable=True)  # 0.0 to 1.0
    needs_human_review = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)
    
    # Relationships
    document = relationship("Document", back_populates="reviews")
    regulation = relationship("Regulation")
    findings = relationship("ReviewFinding", back_populates="review", cascade="all, delete-orphan")


class ReviewFinding(Base):
    """Individual compliance finding within a review."""
    __tablename__ = "review_findings"
    
    id = Column(Integer, primary_key=True, index=True)
    review_id = Column(Integer, ForeignKey("reviews.id"), nullable=False)
    chunk_id = Column(Integer, ForeignKey("chunks.id"), nullable=True)
    regulation_chunk_id = Column(Integer, ForeignKey("regulation_chunks.id"), nullable=True)
    
    compliance_status = Column(String, nullable=False)  # "compliant", "non_compliant", "partial", "uncertain"
    confidence_score = Column(Float, nullable=False)  # 0.0 to 1.0
    reasoning = Column(Text, nullable=False)
    relevant_sections = Column(JSON, nullable=True)  # List of regulation sections cited
    risk_level = Column(String, nullable=True)  # "low", "medium", "high"
    
    # Relationships
    review = relationship("Review", back_populates="findings")
    chunk = relationship("Chunk")
    regulation_chunk = relationship("RegulationChunk")
    feedback = relationship("Feedback", back_populates="finding", cascade="all, delete-orphan")


class Feedback(Base):
    """User feedback on a review finding."""
    __tablename__ = "feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    finding_id = Column(Integer, ForeignKey("review_findings.id"), nullable=False)
    user_verdict = Column(String, nullable=False)  # "correct", "incorrect", "needs_review"
    user_notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    finding = relationship("ReviewFinding", back_populates="feedback")
