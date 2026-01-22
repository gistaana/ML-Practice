"""Compliance review API routes."""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import datetime

from app.core.database import get_db
from app.models.database import (
    Document, Chunk, Review, ReviewFinding, Regulation, RegulationChunk
)
from app.models.schemas import ReviewCreate, ReviewResponse, FindingResponse
from app.services.agent import LegalReasoningAgent
from app.services.rag_service import RAGService
from app.services.confidence import ConfidenceScorer
from app.services.feedback import FeedbackService

router = APIRouter()
agent = LegalReasoningAgent()
rag_service = RAGService()
confidence_scorer = ConfidenceScorer()
feedback_service = FeedbackService()


@router.post("/review/{document_id}", response_model=ReviewResponse)
async def run_compliance_review(
    document_id: int,
    review_data: ReviewCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Run a compliance review on a document.
    """
    # Get document
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Get regulation if specified
    regulation = None
    if review_data.regulation_id:
        regulation = db.query(Regulation).filter(
            Regulation.id == review_data.regulation_id
        ).first()
        if not regulation:
            raise HTTPException(status_code=404, detail="Regulation not found")
    
    # Create review record
    review = Review(
        document_id=document_id,
        regulation_id=review_data.regulation_id,
        status="pending"
    )
    db.add(review)
    db.flush()
    
    try:
        # Get document chunks
        chunks = db.query(Chunk).filter(
            Chunk.document_id == document_id
        ).order_by(Chunk.chunk_index).all()
        
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Document has no processed chunks. Please ensure document was processed correctly."
            )
        
        # Get feedback context if available
        feedback_context = feedback_service.get_feedback_context_for_document(
            document_id, db
        )
        
        # Analyze each chunk
        findings = []
        regulation_domain = regulation.domain if regulation else review_data.regulation_domain
        
        for chunk in chunks:
            # Get RAG results for similarity scores
            rag_results = rag_service.retrieve_relevant_regulations(
                chunk.chunk_text,
                regulation_domain,
                review_data.regulation_id
            )
            rag_similarities = [r['similarity'] for r in rag_results]
            
            # Run agent analysis
            analysis = agent.analyze_compliance(
                chunk.chunk_text,
                regulation_domain,
                review_data.regulation_id,
                feedback_context
            )
            
            # Calculate confidence
            confidence = confidence_scorer.calculate_confidence(
                rag_similarities=rag_similarities,
                compliance_status=analysis["compliance_status"],
                reasoning_length=len(analysis["reasoning"]),
                has_citations=len(analysis["relevant_sections"]) > 0
            )
            
            # Determine if needs human review
            needs_review = confidence_scorer.should_flag_for_review(
                confidence,
                analysis["compliance_status"],
                analysis["risk_level"]
            )
            
            # Find matching regulation chunk if available
            regulation_chunk_id = None
            if rag_results:
                # Get the top result's ID
                top_result_id = rag_results[0]['id']
                reg_chunk = db.query(RegulationChunk).filter(
                    RegulationChunk.embedding_id == top_result_id
                ).first()
                if reg_chunk:
                    regulation_chunk_id = reg_chunk.id
            
            # Create finding
            finding = ReviewFinding(
                review_id=review.id,
                chunk_id=chunk.id,
                regulation_chunk_id=regulation_chunk_id,
                compliance_status=analysis["compliance_status"],
                confidence_score=confidence,
                reasoning=analysis["reasoning"],
                relevant_sections=analysis["relevant_sections"],
                risk_level=analysis["risk_level"]
            )
            db.add(finding)
            findings.append({
                "compliance_status": analysis["compliance_status"],
                "confidence_score": confidence,
                "risk_level": analysis["risk_level"]
            })
        
        # Calculate overall metrics
        overall_confidence = confidence_scorer.calculate_overall_confidence(findings)
        overall_compliance = confidence_scorer.determine_overall_compliance(findings)
        needs_human_review = any(
            confidence_scorer.should_flag_for_review(
                f["confidence_score"],
                f["compliance_status"],
                f["risk_level"]
            )
            for f in findings
        )
        
        # Update review
        review.status = "completed"
        review.overall_compliance = overall_compliance
        review.overall_confidence = overall_confidence
        review.needs_human_review = needs_human_review
        review.completed_at = datetime.utcnow()
        
        db.commit()
        db.refresh(review)
        
        # Get findings for response
        db_findings = db.query(ReviewFinding).filter(
            ReviewFinding.review_id == review.id
        ).all()
        
        return ReviewResponse(
            id=review.id,
            document_id=review.document_id,
            regulation_id=review.regulation_id,
            status=review.status,
            overall_compliance=review.overall_compliance,
            overall_confidence=review.overall_confidence,
            needs_human_review=review.needs_human_review,
            created_at=review.created_at,
            completed_at=review.completed_at,
            findings=[
                FindingResponse(
                    id=f.id,
                    compliance_status=f.compliance_status,
                    confidence_score=f.confidence_score,
                    reasoning=f.reasoning,
                    relevant_sections=f.relevant_sections or [],
                    risk_level=f.risk_level,
                    chunk_id=f.chunk_id
                )
                for f in db_findings
            ]
        )
    
    except Exception as e:
        review.status = "failed"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Error running review: {str(e)}")


@router.get("/review/{review_id}", response_model=ReviewResponse)
def get_review(
    review_id: int,
    db: Session = Depends(get_db)
):
    """Get a specific review by ID."""
    review = db.query(Review).filter(Review.id == review_id).first()
    if not review:
        raise HTTPException(status_code=404, detail="Review not found")
    
    findings = db.query(ReviewFinding).filter(
        ReviewFinding.review_id == review_id
    ).all()
    
    return ReviewResponse(
        id=review.id,
        document_id=review.document_id,
        regulation_id=review.regulation_id,
        status=review.status,
        overall_compliance=review.overall_compliance,
        overall_confidence=review.overall_confidence,
        needs_human_review=review.needs_human_review,
        created_at=review.created_at,
        completed_at=review.completed_at,
        findings=[
            FindingResponse(
                id=f.id,
                compliance_status=f.compliance_status,
                confidence_score=f.confidence_score,
                reasoning=f.reasoning,
                relevant_sections=f.relevant_sections or [],
                risk_level=f.risk_level,
                chunk_id=f.chunk_id
            )
            for f in findings
        ]
    )


@router.get("/documents/{document_id}/reviews", response_model=List[ReviewResponse])
def get_document_reviews(
    document_id: int,
    db: Session = Depends(get_db)
):
    """Get all reviews for a document."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    reviews = db.query(Review).filter(
        Review.document_id == document_id
    ).order_by(Review.created_at.desc()).all()
    
    result = []
    for review in reviews:
        findings = db.query(ReviewFinding).filter(
            ReviewFinding.review_id == review.id
        ).all()
        
        result.append(ReviewResponse(
            id=review.id,
            document_id=review.document_id,
            regulation_id=review.regulation_id,
            status=review.status,
            overall_compliance=review.overall_compliance,
            overall_confidence=review.overall_confidence,
            needs_human_review=review.needs_human_review,
            created_at=review.created_at,
            completed_at=review.completed_at,
            findings=[
                FindingResponse(
                    id=f.id,
                    compliance_status=f.compliance_status,
                    confidence_score=f.confidence_score,
                    reasoning=f.reasoning,
                    relevant_sections=f.relevant_sections or [],
                    risk_level=f.risk_level,
                    chunk_id=f.chunk_id
                )
                for f in findings
            ]
        ))
    
    return result
